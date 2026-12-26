"""Train many separate brains at the same time, on a GPU if there is one.

The rule is the one in `trace_rl.TraceRL`; every tensor only gets one more axis at the front,
one entry per brain. Brains never share anything: strengths, scenes and results stay apart.
With a single brain on the CPU the results are those of `TraceRL` (see tests/test_many.py).
"""

import numpy as np
import torch

from core.connectivity import INPUT_REGIONS, learning_share
from interfaces.sensory import (
    _OTHER_OBJECT_GAIN, EYE_REGIONS, FULL_CLOSING_M_S, FULL_SPEED_M_S, FULL_WIDTH_M,
    DISTANT_M, FAR_M, NEAR_EDGE_M, NEAR_M)

from .arena import REWARD_KINDS
from .policy import BRAIN_STEPS, READ_STEPS, TEMPERATURE, CommandReadout
from .trace_rl import (
    _BORED_CURIOSITY, _FULL_REGION_ERROR, _FULL_SHIFT, _MIN_ALERTNESS, _PERFECT_REWARD,
    _SILENT_SLOPE, _TRACE_DECISIONS, _TRY, _USUAL_RATE, try_neglected)

_FIELDS = ("bearing_rad", "distance_m", "speed_m_s", "closing_m_s", "width_m", "in_view",
           "certainty", "position_confidence", "is_target")


class LateEncoder:
    """Hand on the measurements; `ManyBrains.drive` turns them into drive for all brains."""

    def __init__(self, encoder):
        self.leg_neurons = encoder.leg_neurons

    def encode_arrays(self, **fields):
        # The last column is 1. An arena that hides the object multiplies everything by 0.
        columns = [np.nan_to_num(np.asarray(fields[n], dtype=float)) for n in _FIELDS]
        return {"seen": np.stack((*columns, np.ones_like(columns[0])), -1)}


class ManyBrains:
    """The strengths, biases and wiring of several brains of the same size."""

    def __init__(self, brains, encoder, device="cpu"):
        first, self.device = brains[0], torch.device(device)
        self.half, self.regions, self.count = first.half_size, first.regions, len(brains)
        index = torch.stack([b.synapses.index for b in brains]).to(self.device)
        self.target, self.source = index[:, 0], index[:, 1]
        self.flat = self.target * 2 * self.half + self.source
        self.sign = torch.stack([b.synapses.sign for b in brains]).to(self.device)
        self.leak = first.neurons.step_fraction.to(self.device)
        self.strength = torch.stack([b.synapses.strength.detach() for b in brains]).to(self.device)
        self.bias = torch.stack([b.neurons.bias.detach() for b in brains]).to(self.device)
        self.readout = CommandReadout(first).weights.to(self.device)
        self.out = first.regions["descending"]
        self.gain, self.layouts = encoder.gain, [
            [torch.as_tensor(x, device=self.device) for x in layout]
            for layout in (encoder._motion, encoder._detail)]

    def matrix(self, strength, nets):
        sign = self.sign[nets]
        weight = torch.where(sign == 0, strength, sign * strength.abs())
        return torch.zeros(len(strength), 2 * self.half ** 2, device=self.device).scatter_(
            1, self.flat[nets], weight).view(-1, self.half, 2 * self.half)

    def drive(self, observations):
        """Encode one observation per brain, as `SensoryEncoder.encode_arrays` does."""
        seen = torch.as_tensor(np.stack([o["seen"][:, 0] for o in observations]), device=self.device)
        legs = torch.as_tensor(np.stack([o["leg_input"] for o in observations]), device=self.device)
        bearing, distance, speed, closing, width, in_view, sure, trust, target, on = seen.unbind(-1)
        near = 1 / (1 + torch.exp((distance - NEAR_M) / NEAR_EDGE_M))
        far = 1 / (1 + torch.exp((FAR_M - distance) / NEAR_EDGE_M))
        distant = 1 / (1 + torch.exp((DISTANT_M - distance) / NEAR_EDGE_M))
        width = (width / FULL_WIDTH_M).clamp(0, 1)
        attention = torch.where(target > 0, 1.0, _OTHER_OBJECT_GAIN) * trust * on
        motion = torch.stack(((speed / FULL_SPEED_M_S).clamp(0, 1),
                              (closing / FULL_CLOSING_M_S).clamp(0, 1),
                              near, width, far, distant), -1) * attention[..., None]
        detail = torch.stack((sure, 1 - sure, near, width, far, distant), -1)
        detail = detail * (target * in_view * on)[..., None]
        external = torch.zeros(*bearing.shape, 2, self.half, device=self.device)
        for name, (channel, preferred, spacing), values in zip(
                EYE_REGIONS, self.layouts, (motion, detail)):
            gap = torch.stack((preferred, -preferred)) - bearing[..., None, None]
            gap = (gap + torch.pi) % (2 * torch.pi) - torch.pi
            bumps = values[..., None, channel] * torch.exp(-0.5 * (gap / spacing) ** 2)
            external[..., self.regions[name]] = (self.gain * bumps).float()
        external[..., self.regions[INPUT_REGIONS[-1]]] = legs.float()
        return external

    @staticmethod
    def rate(potential):
        return torch.tanh(torch.relu(potential))

    def step(self, matrix, bias, potential, rate, external):
        seen = torch.cat((rate, rate.flip(2)), -1).flatten(1, 2)
        current = (seen @ matrix.mT).view_as(rate) + external
        return potential + self.leak * (current + bias[:, None, None] - potential)

    def logits(self, mean_rate):
        return torch.einsum("csn,gbsn->gbc", self.readout, mean_rate[..., self.out]) / TEMPERATURE

    @torch.inference_mode()
    def evaluate(self, strength, bias, arenas) -> list[dict[str, float]]:
        """Score every brain on its own copy of the arena, without exploring."""
        nets = torch.arange(self.count, device=self.device)
        matrix, decisions = self.matrix(strength, nets), arenas[0].decisions
        potential = torch.zeros(self.count, arenas[0].copies, 2, self.half, device=self.device)
        rate, seen = self.rate(potential), [a.observe() for a in arenas]
        reward, success = np.zeros(self.count), []
        for _ in range(decisions):
            external, total = self.drive(seen), 0
            for step in range(BRAIN_STEPS):
                potential = self.step(matrix, bias, potential, rate, external)
                rate = self.rate(potential)
                if step >= BRAIN_STEPS - READ_STEPS:
                    total = total + rate
            command = self.logits(total / READ_STEPS).argmax(-1).cpu().numpy()
            played = [a.step(c) for a, c in zip(arenas, command)]
            seen = [p[0] for p in played]
            reward += [p[1].mean() for p in played]
            success.append([a.succeeding for a in arenas])
        solved = np.mean(success[-5:], axis=0) >= arenas[0].steady
        return [{"reward": r, "success": float(s)} for r, s in zip(reward, solved.mean(-1))]


class _Adam:
    """Adam with one step count and one step size per brain."""

    def __init__(self, like):
        self.first, self.second = torch.zeros_like(like), torch.zeros_like(like)
        self.steps = torch.zeros(len(like), dtype=torch.float64, device=like.device)

    def change(self, nets, grad, lr):
        shape = (-1,) + (1,) * (grad.ndim - 1)
        self.steps[nets] += 1
        first = self.first[nets].lerp(grad, 0.1)
        second = self.second[nets] * 0.999 + 0.001 * grad * grad
        self.first[nets], self.second[nets] = first, second
        size = (lr / (1 - 0.9 ** self.steps[nets])).view(shape).to(grad.dtype)
        spread = (1 - 0.999 ** self.steps[nets]).sqrt().view(shape).to(grad.dtype)
        return -size * first / (second.sqrt() / spread + 1e-8)


class ManyTraceRL:
    """`TraceRL` with its default choices, for all brains in `ManyBrains`."""

    def __init__(self, brains: ManyBrains, *, lr: float = 3e-3, value_lr: float = 0.03,
                 discount: float = 0.95, trace_decay: float = 0.9, changes_per_run: int = 8,
                 message_decisions: int = 2, right_share: float = 0.3, curiosity: float = 0.03):
        self.brains, self.lr, self.value_lr = brains, lr, value_lr
        self.discount, self.trace_decay = discount, trace_decay
        self.changes_per_run, self.right_share = changes_per_run, right_share
        self.message_steps, self.curiosity = message_decisions * BRAIN_STEPS, curiosity
        count, features, device = brains.count, brains.half + 1, brains.device
        self.may_learn = torch.as_tensor(learning_share(brains.regions), device=device)
        self.boredom, self.lessons = np.zeros(count), [{} for _ in range(count)]
        self.value = torch.zeros(count, features, device=device)
        self.usual = torch.zeros(count, len(REWARD_KINDS), features, device=device)
        self.adam = _Adam(brains.strength), _Adam(brains.bias), _Adam(self.value)

    def _message(self, chosen, slopes, rates, matrix):
        brains = self.brains
        start = torch.zeros_like(rates[-1])
        start[..., brains.out] = torch.einsum("gbc,csn->gbsn", chosen, brains.readout) / READ_STEPS
        told = carried = influence = torch.zeros_like(start)
        pushes, sources = [], []
        steps = list(zip(slopes, rates[:-1], rates[1:]))[-self.message_steps:]
        for back, (slope, before, after) in enumerate(reversed(steps)):
            heard = told + start if back < READ_STEPS else told
            influence = influence + heard * after
            carried = carried + heard * slope
            push = brains.leak * carried
            carried = carried - push
            pushes.append(push)
            sources.append(before)
            sent = (push.flatten(1, 2) @ matrix).view(*push.shape[:-1], -1)
            told = sent[..., :brains.half] + sent[..., brains.half:].flip(2)
        return torch.stack(pushes, 1), torch.stack(sources, 1), influence

    @torch.no_grad()
    def update(self, nets: list[int], arenas: list) -> None:
        """Play one lesson with the brains `nets`, each in its own arena, and learn from it."""
        brains, decisions, lesson = self.brains, arenas[0].decisions, type(arenas[0])
        numbers, nets = list(nets), torch.as_tensor(nets, device=brains.device)
        known = [self.lessons[n].get(lesson, (1.0, 0.0)) for n in numbers]
        alertness = torch.tensor([k[0] for k in known], dtype=torch.float64, device=brains.device)
        curiosity = torch.tensor(self.curiosity + _BORED_CURIOSITY * self.boredom[numbers],
                                 dtype=torch.float32, device=brains.device)[:, None]
        matrix = brains.matrix(brains.strength[nets], nets)
        seen = [a.reset() for a in arenas]
        potential = torch.zeros(len(numbers), arenas[0].copies, 2, brains.half, device=brains.device)
        slopes, rates = [], [brains.rate(potential)]
        run = {n: [] for n in ("pushes", "sources", "influence", "features", "rewards", "kinds")}
        learned, total = 0, np.zeros(len(numbers))
        learn_every = max(1, decisions // self.changes_per_run)
        for decision in range(decisions + 1):
            external, bias = brains.drive(seen), brains.bias[nets]
            for _ in range(BRAIN_STEPS):
                potential = brains.step(matrix, bias, potential, rates[-1], external)
                rates.append(brains.rate(potential))
                silent = _SILENT_SLOPE * potential.clamp(max=0).exp()
                slopes.append(torch.where(potential > 0, 1 - rates[-1].square(), silent))
            slopes, rates = slopes[-self.message_steps - 1:], rates[-self.message_steps - 2:]
            mean_rate = torch.stack(rates[-BRAIN_STEPS:]).mean(0)
            both = mean_rate.sum(-2)
            run["features"].append(torch.cat((both, torch.ones_like(both[..., :1])), -1))
            if decision == decisions or decision - learned == learn_every:
                self._learn(run, learned, nets, alertness)
                matrix = brains.matrix(brains.strength[nets], nets)
                learned = decision
            if decision == decisions:
                break
            chances = brains.logits(torch.stack(rates[-READ_STEPS:]).mean(0)).log_softmax(-1)
            if _TRY:
                chances = try_neglected(chances.exp()).log()
            command = torch.multinomial(chances.exp().flatten(0, 1), 1, True).view(len(numbers), -1)
            chosen = torch.nn.functional.one_hot(command, chances.shape[-1]) - chances.exp()
            pushes, sources, influence = self._message(chosen, slopes, rates, matrix)
            run["pushes"].append(pushes)
            run["sources"].append(sources)
            run["influence"].append(influence)
            if decision >= _TRACE_DECISIONS:
                run["pushes"][decision - _TRACE_DECISIONS] = None
                run["sources"][decision - _TRACE_DECISIONS] = None
            played = [a.step(c) for a, c in zip(arenas, command.cpu().numpy())]
            seen, reward = [p[0] for p in played], np.stack([p[1] for p in played])
            total += reward.astype(np.float32).mean(-1)
            reward = torch.as_tensor(reward, dtype=torch.float32, device=brains.device)
            run["rewards"].append(
                reward - curiosity * chances.gather(-1, command[..., None])[..., 0])
            run["kinds"].append(torch.as_tensor(
                np.stack([a.kinds for a in arenas]), dtype=torch.float32, device=brains.device))
        for i, n in enumerate(numbers):
            self._judge_results(n, lesson, *known[i], total[i] / decisions)

    def _judge_results(self, net, lesson, alertness, usual, reward) -> None:
        shift = min(1.0, abs(reward - usual) / _FULL_SHIFT)
        usual += 0.2 * (reward - usual)
        unmet = max(0.0, 1 - usual / _PERFECT_REWARD)
        alertness = max(_MIN_ALERTNESS, 0.7 * alertness + 0.3 * max(shift, unmet))
        self.boredom[net] = 0.7 * self.boredom[net] + 0.3 * unmet * (1 - shift)
        self.lessons[net][lesson] = alertness, usual

    def _credit(self, outcomes, expected, start):
        surprise = outcomes[start:] + self.discount * expected[start + 1:] - expected[start:-1]
        credit, running = torch.empty_like(outcomes), torch.zeros_like(outcomes[0])
        for decision in reversed(range(len(outcomes))):
            running = self.discount * self.trace_decay * running
            if decision >= start:
                running = running + surprise[decision - start]
            credit[decision] = running
        return surprise, credit

    def _learn(self, run, start, nets, alertness) -> None:
        brains, half = self.brains, self.brains.half
        features = torch.stack(run["features"])
        surprise, credit = self._credit(
            torch.stack(run["rewards"]),
            torch.einsum("tgbf,gf->tgb", features, self.value[nets]), start)
        change, bias_change = 0.0, 0.0
        for decision in range(max(0, len(credit) - _TRACE_DECISIONS), len(credit)):
            push = run["pushes"][decision] * credit[decision][:, None, :, None, None]
            rate = run["sources"][decision]
            source = torch.cat((rate, rate.flip(3)), -1)
            change = change + push.flatten(1, 3).mT @ source.flatten(1, 3)
            bias_change = bias_change + push.sum((1, 2, 3))
        value_change = torch.einsum("tgb,tgbf->gf", credit, features[:-1])
        size = self._blame(run, features, start, nets) * self.may_learn

        scale = 1 / (surprise.shape[0] * surprise.shape[2])
        strength, sign = brains.strength[nets], brains.sign[nets]
        facing = torch.where(sign == 0, 1.0, sign * strength.sign())
        grad = -scale * change.flatten(1).gather(1, brains.flat[nets]) * facing
        lr = self.lr * alertness
        brains.strength[nets] = strength + size.gather(
            1, brains.target[nets]) * self.adam[0].change(nets, grad, lr)
        brains.bias[nets] += size * self.adam[1].change(nets, -scale * bias_change, lr)
        self.value[nets] += self.adam[2].change(
            nets, -scale * value_change, torch.full_like(alertness, self.value_lr))

    def _blame(self, run, features, start, nets):
        surprise, credit = self._credit(
            torch.stack(run["kinds"]),
            torch.einsum("tgbf,gkf->tgbk", features, self.usual[nets]), start)
        seen = features[start:-1]
        self.usual[nets] += _USUAL_RATE * torch.einsum("tgbk,tgbf->gkf", surprise, seen) / (
            seen.square().sum((0, 2, 3))[:, None, None])
        influence, wrong, total = torch.stack(run["influence"]), 0.0, 0.0
        for kind in credit.unbind(-1):
            effect = kind[..., None, None] * influence
            wrong = wrong + (-effect).clamp(min=0).sum((0, 2, 3))
            total = total + effect.abs().sum((0, 2, 3))
        out = torch.ones_like(wrong)
        for name, mine in self.brains.regions.items():
            if name in INPUT_REGIONS:
                continue
            share = wrong[:, mine].sum(1) / total[:, mine].sum(1).clamp(min=1e-12)
            region = (share / _FULL_REGION_ERROR).clamp(max=1)[:, None]
            neuron = wrong[:, mine] / wrong[:, mine].amax(1, keepdim=True).clamp(min=1e-12)
            out[:, mine] = region * neuron.square()
        return self.right_share + (1 - self.right_share) * out


class ManyEProp(ManyTraceRL):
    """The e-prop control of `experiments.brain_rl.EProp`, for all brains in `ManyBrains`."""

    def __init__(self, brains: ManyBrains, **settings):
        super().__init__(brains, **settings)
        commands = brains.readout.shape[0]
        self.feedback = torch.randn(
            brains.count, commands, 2, brains.half, device=brains.device) / commands ** 0.5

    def update(self, nets: list[int], arenas: list) -> None:
        self.playing = list(nets)
        super().update(nets, arenas)

    def _message(self, chosen, slopes, rates, matrix):
        heard = torch.einsum("gbc,gcsn->gbsn", chosen, self.feedback[self.playing]) / READ_STEPS
        carried, influence = torch.zeros_like(heard), torch.zeros_like(heard)
        pushes, sources = [], []
        steps = list(zip(slopes, rates[:-1], rates[1:]))[-self.message_steps:]
        for back, (slope, before, after) in enumerate(reversed(steps)):
            if back < READ_STEPS:
                carried = carried + heard * slope
                influence = influence + heard * after
            push = self.brains.leak * carried
            carried = carried - push
            pushes.append(push)
            sources.append(before)
        return torch.stack(pushes, 1), torch.stack(sources, 1), influence

    def _judge_results(self, *_) -> None:
        """No boredom and no change of alertness."""

    def _blame(self, run, features, start, nets):
        return torch.ones(len(nets), self.brains.half, device=self.brains.device)
