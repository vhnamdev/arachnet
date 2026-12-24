"""ArachNet's own learning rule: every connection learns from its trace and a surprise.

These ingredients replace backpropagation through time:
1. Trace. A connection is marked when its source was active, its target could still
   respond, and the target pushed toward the command that was then chosen. A silent neuron
   still responds a little, less the deeper it is silenced, so it can learn to speak again.
2. Message. After every command, a message runs back from the descending neurons through
   the neurons that could respond just then, and tells each one how much it argued for it.
3. Surprise. One broadcast number says whether things went better than expected.
4. Blame on two levels. Every neuron belongs to one region. First the region is judged
   as a whole, then each of its neurons by the square of its own error, so the neurons
   behind a mistake change most. Every kind of reward and penalty is judged
   against what is usual for it, so one kind cannot hide a mistake in another.
5. Alertness. While whole runs keep turning out as usual, every change gets smaller. When
   results shift, for better or worse, changes grow again (Pearce and Hall 1980). What is
   usual is remembered per lesson, so the brain calms down only in lessons that go well.
6. Boredom. When results stay poor and nothing changes, rare commands feel better.
7. Change = trace x surprise x blame x alertness.

The form follows reward-based e-prop (Bellec et al. 2020), adapted to rate neurons. Real
brains are not known to send messages back along the same strengths; that is assumed.
"""

import torch
from torch.distributions import Categorical

from core.connectivity import INPUT_REGIONS
from core.network import BrainNetwork
from core.neuron import HOLD
from interfaces.motor import COMMANDS

from .arena import REWARD_KINDS
from .policy import BRAIN_STEPS, CommandReadout, as_drive, value_features


# A shift of this much reward per decision makes the brain fully alert.
_FULL_SHIFT = 0.15
_MIN_ALERTNESS = 0.05
# How strongly a neuron just below its threshold still responds to the message. The real slope
# there is 0, which would keep a silent neuron silent forever (as in e-prop).
_SILENT_SLOPE = 0.3
import os
REPLAY = int(os.environ.get('REPLAY', 0)); CLIP = float(os.environ.get('CLIP', 0.2)); PARTS = int(os.environ.get('PARTS', 1))
MEMORY = int(os.environ.get('MEMORY', 0)); MAX_AGE = 4
_BORED_CURIOSITY = 0.3
# A region counts as entirely wrong once this share of its influence was wrong.
_FULL_REGION_ERROR = 0.8
# Learning speed of what is usual for each kind of reward.
_USUAL_RATE = 0.3


class TraceRL:
    """Learn while playing: strengths change several times within a run.

    Traces carry over from one change to the next. They are computed from the stored pushes
    and source activity, which gives exactly what each connection would collect moment by
    moment, without keeping one trace per connection and arena copy.
    """

    def __init__(self, brain: BrainNetwork, *, lr: float = 3e-3, value_lr: float = 0.03,
                 discount: float = 0.95, trace_decay: float = 0.9,
                 changes_per_run: int = 8, message_steps: int = 4,
                 right_share: float = 0.3, judge_neurons: bool = True,
                 curiosity: float = 0.03, adapt_alertness: bool = True,
                 can_be_bored: bool = True, settles: bool = True):
        if changes_per_run < 1:
            raise ValueError("Learning needs at least one change per run")
        if message_steps < 1:
            raise ValueError("The message needs at least one step to leave the descending region")
        self.brain, self.readout = brain, CommandReadout(brain)
        self.discount, self.trace_decay = discount, trace_decay
        self.changes_per_run, self.message_steps = changes_per_run, message_steps
        self.right_share, self.judge_neurons = right_share, judge_neurons
        self.lr, self.curiosity = lr, curiosity
        self.adapt_alertness, self.can_be_bored = adapt_alertness, can_be_bored
        self.alertness, self.usual_reward, self.boredom = 1.0, 0.0, 0.0
        # A brain that settles remembers how each lesson usually goes. It calms down in the
        # lessons that go well and stays alert in the others.
        self.settles, self.lessons = settles, {}
        self.target, self.source = brain.synapses.index
        # Sources are smoothed at the speed of their target, so keep one copy per speed.
        self.learns_speed = brain.neurons.learns_speed
        if self.learns_speed:
            taus = torch.logspace(-2, 0.3, 9)
            self.speeds = -torch.expm1(-brain.dt / taus).flip(0)
            if HOLD:
                self.speeds = self.speeds.repeat(2)
                self.gated = torch.arange(18) >= 9
            self._mix_speeds()
        else:
            self.speeds, self.speed_of = torch.unique(
                brain.neurons.step_fraction, return_inverse=True)
            self.gated = self.speeds == brain.neurons.step_fraction[brain.regions['arcuate_body'].start]
        features = value_features(brain, brain.rest()).shape[-1]
        self.value = torch.zeros(features)
        self.usual = torch.zeros(len(REWARD_KINDS), features)
        self.optimizer = torch.optim.Adam(brain.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam([self.value], lr=value_lr)

    @torch.no_grad()
    def _mix_speeds(self):
        '''Express every neuron's speed as a mix of the two nearest speeds with a trace.'''
        grid = self.speeds[:9]
        mine = self.brain.neurons.step_fraction.detach().clamp(grid[0], grid[-1])
        high = torch.searchsorted(grid, mine).clamp(1, len(grid) - 1)
        low = high - 1
        part = (mine - self.speeds[low]) / (self.speeds[high] - self.speeds[low])
        if HOLD:
            low, high = (x + 9 * self.brain.neurons._arcuate for x in (low, high))
        self.mix = torch.zeros(len(self.speeds), len(mine))
        self.mix[low, torch.arange(len(mine))] = 1 - part
        self.mix[high, torch.arange(len(mine))] += part

    def message(self, chosen: torch.Tensor, slope: torch.Tensor,
                matrix: torch.Tensor) -> torch.Tensor:
        """Tell each neuron how much it argued for the chosen command: (copies, 2, half).

        `chosen` is the command minus what the brain would have done on average. Each step
        carries the message one connection further back. A neuron passes it on as far as
        it can still respond.
        """
        half = self.brain.half_size
        start = torch.zeros_like(slope)
        start[..., self.readout.region] = torch.einsum(
            "bc,csn->bsn", chosen, self.readout.weights)
        told = start
        for _ in range(self.message_steps):
            back = (told * slope) @ matrix
            told = start + back[..., :half] + back[..., half:].flip(1)
        return told

    def blame(self, influence: torch.Tensor, credit: torch.Tensor) -> torch.Tensor:
        """Return how much each neuron changes, from `right_share` up to 1.

        `influence` is (decisions, copies, 2, half) and `credit` (decisions, copies, kinds).
        A neuron was wrong when it argued for a command that turned out worse than usual,
        or against one that turned out better. Blame only sets the size of a change, never
        its direction, so praise and criticism weigh the same. The input regions only report
        what the eyes see, so they are not judged and always change fully.
        """
        wrong = total = 0.0
        for kind in credit.unbind(-1):
            effect = kind[..., None, None] * influence
            wrong = wrong + (-effect).clamp(min=0).sum((0, 1, 2))
            total = total + effect.abs().sum((0, 1, 2))
        out = torch.ones_like(wrong)
        for name, mine in self.brain.regions.items():
            if name in INPUT_REGIONS:
                continue
            share = wrong[mine].sum() / total[mine].sum().clamp(min=1e-12)
            region_error = (share / _FULL_REGION_ERROR).clamp(max=1)
            neuron_error = wrong[mine] / wrong[mine].max().clamp(min=1e-12)
            out[mine] = region_error * neuron_error.square()
        return self.right_share + (1 - self.right_share) * out

    @torch.no_grad()
    def update(self, arena, decisions: int) -> float:
        """Learn while playing one run per arena copy and return the mean reward per run."""
        brain, neurons, half = self.brain, self.brain.neurons, self.brain.half_size
        matrix = brain.synapses.matrix()
        dense = matrix.to_dense() if matrix.is_sparse else matrix
        observation = arena.reset()
        potential = brain.rest(arena.copies)
        smoothed = potential.new_zeros(len(self.speeds), arena.copies, 2, 2 * half)
        bias_smoothed = potential.new_zeros(len(self.speeds), len(potential))
        speed_trace = torch.zeros_like(potential)
        speeds = self.speeds[:, None, None, None]
        if self.settles:
            self.alertness, self.usual_reward = self.lessons.get(type(arena), (1.0, 0.0))
        run = {name: [] for name in (
            "pushes", "influence", "sources", "constants", "speeds", "features", "rewards", "kinds")}
        learned, total, tape = 0, 0.0, []
        learn_every = max(1, decisions // self.changes_per_run)
        curiosity = self.curiosity + _BORED_CURIOSITY * self.boredom

        for decision in range(decisions + 1):
            motion, detail = as_drive(observation)
            external = torch.zeros_like(potential)
            external[..., brain.regions["motion_input"]] = motion
            external[..., brain.regions["detail_input"]] = detail
            gate = neurons.gate(external) if HOLD else external.new_ones(len(external))
            gated_speeds = torch.where(self.gated[:, None], self.speeds[:, None] * gate, self.speeds[:, None])
            spread = neurons.spread(gate)
            mean_rate, mean_slope = torch.zeros_like(potential), torch.zeros_like(potential)
            mean_smoothed = torch.zeros_like(smoothed)
            mean_speed, fraction = torch.zeros_like(potential), neurons.step_fraction
            for _ in range(BRAIN_STEPS):
                rate = neurons.rate(potential)
                smoothed += gated_speeds[:, :, None, None] * (torch.cat((rate, rate.flip(1)), -1) - smoothed)
                bias_smoothed += gated_speeds * (1 - bias_smoothed)
                drive = brain.synapses.current(matrix, rate) + external
                if self.learns_speed:
                    speed_trace = speed_trace + spread * ((drive + neurons.bias - potential) - fraction * speed_trace)
                    mean_speed += speed_trace / BRAIN_STEPS
                potential = neurons(potential, drive, gate)
                rate = neurons.rate(potential)
                mean_rate += rate / BRAIN_STEPS
                mean_slope += _slope(potential, rate) / BRAIN_STEPS
                mean_smoothed += smoothed / BRAIN_STEPS
            run["features"].append(value_features(brain, mean_rate))
            if decision == decisions or decision - learned == learn_every:
                self._learn(run, learned)
                matrix = brain.synapses.matrix()
                dense = matrix.to_dense() if matrix.is_sparse else matrix
                learned = decision
            if decision == decisions:
                tape.append((motion, detail, None, None))
                break
            policy = Categorical(logits=self.readout.logits(mean_rate))
            command = policy.sample()
            tape.append((motion, detail, command, policy.log_prob(command)))
            chosen = torch.nn.functional.one_hot(command, len(COMMANDS)) - policy.probs
            told = self.message(chosen, mean_slope, dense)
            run["pushes"].append(told * mean_slope)
            run["influence"].append(told * mean_rate)
            run["sources"].append(mean_smoothed); run["speeds"].append(mean_speed)
            run["constants"].append(bias_smoothed.clone())
            observation, reward = arena.step(command.numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32)
            total += reward.mean().item()
            # Rarely chosen commands feel a little better, so no habit locks in early.
            run["rewards"].append(reward - curiosity * policy.log_prob(command))
            run["kinds"].append(torch.as_tensor(arena.kinds, dtype=torch.float32))
        if MEMORY:
            self._review(type(arena), tape, run)
        else:
            for _ in range(REPLAY):
                self._replay(tape, run['rewards'], run['kinds'])
        self._judge_results(total / decisions, arena.satisfying_reward)
        self.lessons[type(arena)] = self.alertness, self.usual_reward
        return total

    def _review(self, lesson, tape, run):
        '''Keep the most surprising runs for a while and practice them more often.'''
        surprise, _ = self._credit(torch.stack(run['rewards']), torch.stack(run['features']) @ self.value, 0)
        fresh = [torch.stack([x[i] for x in tape[:-1]]) for i in range(4)]
        fresh += [torch.stack(run['rewards']), torch.stack(run['kinds']),
                  torch.stack((tape[-1][0], tape[-1][1].new_zeros(1).expand_as(tape[-1][0])))[:1], tape[-1][1][None]]
        matter, age = surprise.abs().mean(0), torch.zeros(surprise.shape[1])
        if MEMORY == 2:  # control: keep and pick runs at random
            matter = torch.rand_like(matter) * 1e-3 + 1
        if not hasattr(self, 'kept'):
            self.kept, self.reviewed = {}, []
        if lesson in self.kept:
            old, old_matter, old_age = self.kept[lesson]
            fresh = [torch.cat((a, b), 1) for a, b in zip(fresh, old)]
            matter, age = torch.cat((matter, old_matter)), torch.cat((age, old_age + 1))
        # Importance fades with age, and what is too old is dropped however important it was.
        weight = matter * 0.8 ** age * (age <= MAX_AGE)
        for _ in range(REPLAY):
            pick = torch.multinomial(weight, len(surprise[0]), replacement=False)
            self.reviewed.append(float((age[pick] > 0).float().mean()))
            motion, detail, command, before, rewards, kinds, last_motion, last_detail = (x[:, pick] for x in fresh)
            relived = [*zip(motion, detail, command, before), (last_motion[0], last_detail[0], None, None)]
            # Runs that are picked more often count less each time, so the lesson is not distorted.
            fair = (weight[pick] ** -0.5); fair = fair / fair.mean()
            self._replay(relived, list(rewards), list(kinds), fair)
        best = weight.topk(len(surprise[0])).indices
        self.kept[lesson] = [x[:, best] for x in fresh], matter[best], age[best]

    def _replay(self, tape, rewards, kinds, fair=None):
        '''Relive the finished runs with the present strengths and learn from them again.'''
        brain, neurons, half = self.brain, self.brain.neurons, self.brain.half_size
        speeds = self.speeds[:, None, None, None]
        for part in torch.randperm(len(tape[0][2])).chunk(PARTS):
            matrix = brain.synapses.matrix()
            dense = matrix.to_dense() if matrix.is_sparse else matrix
            potential = brain.rest(len(part))
            smoothed = potential.new_zeros(len(self.speeds), len(part), 2, 2 * half)
            bias_smoothed = potential.new_zeros(len(self.speeds), len(potential))
            speed_trace = torch.zeros_like(potential)
            run = {name: [] for name in ("pushes", "influence", "sources", "constants", "speeds", "features")}
            ratios = []
            for motion, detail, command, before in tape:
                external = torch.zeros_like(potential)
                external[..., brain.regions["motion_input"]] = motion[part]
                external[..., brain.regions["detail_input"]] = detail[part]
                gate = neurons.gate(external) if HOLD else external.new_ones(len(external))
                gated_speeds = torch.where(self.gated[:, None], self.speeds[:, None] * gate, self.speeds[:, None])
                spread = neurons.spread(gate)
                mean_rate, mean_slope = torch.zeros_like(potential), torch.zeros_like(potential)
                mean_smoothed = torch.zeros_like(smoothed)
                mean_speed, fraction = torch.zeros_like(potential), neurons.step_fraction
                for _ in range(BRAIN_STEPS):
                    rate = neurons.rate(potential)
                    smoothed += gated_speeds[:, :, None, None] * (torch.cat((rate, rate.flip(1)), -1) - smoothed)
                    bias_smoothed += gated_speeds * (1 - bias_smoothed)
                    drive = brain.synapses.current(matrix, rate) + external
                    if self.learns_speed:
                        speed_trace = speed_trace + spread * ((drive + neurons.bias - potential) - fraction * speed_trace)
                        mean_speed += speed_trace / BRAIN_STEPS
                    potential = neurons(potential, drive, gate)
                    rate = neurons.rate(potential)
                    mean_rate += rate / BRAIN_STEPS
                    mean_slope += _slope(potential, rate) / BRAIN_STEPS
                    mean_smoothed += smoothed / BRAIN_STEPS
                run["features"].append(value_features(brain, mean_rate))
                if command is None:
                    break
                policy = Categorical(logits=self.readout.logits(mean_rate))
                chosen = torch.nn.functional.one_hot(command[part], len(COMMANDS)) - policy.probs
                told = self.message(chosen, mean_slope, dense)
                run["pushes"].append(told * mean_slope); run["influence"].append(told * mean_rate)
                run["sources"].append(mean_smoothed); run["speeds"].append(mean_speed); run["constants"].append(bias_smoothed.clone())
                ratios.append((policy.log_prob(command[part]) - before[part]).exp())
            run["rewards"] = [r[part] for r in rewards]; run["kinds"] = [k[part] for k in kinds]
            self._learn(run, 0, torch.stack(ratios), None if fair is None else fair[part])

    def _judge_results(self, reward: float, satisfying: float) -> None:
        """Compare the finished runs with what runs usually give."""
        shift = min(1.0, abs(reward - self.usual_reward) / _FULL_SHIFT)
        self.usual_reward += 0.2 * (reward - self.usual_reward)
        unmet = max(0.0, 1 - self.usual_reward / satisfying)
        self._adjust_alertness(max(shift, unmet) if self.settles else shift)
        if self.can_be_bored:
            self.boredom = 0.7 * self.boredom + 0.3 * unmet * (1 - shift)

    def _adjust_alertness(self, shift: float) -> None:
        if self.adapt_alertness:
            self.alertness = max(_MIN_ALERTNESS, 0.7 * self.alertness + 0.3 * shift)

    def _credit(self, outcomes: torch.Tensor, expected: torch.Tensor,
                start: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the surprises since decision `start` and what they give each decision.

        `outcomes` holds one entry per decision of the run and `expected` one more.
        """
        # Surprise: what came, plus what is expected now, minus what was expected before.
        surprise = outcomes[start:] + self.discount * expected[start + 1:] - expected[start:-1]
        # A fading trace meets later surprises too, each one weighted by the fading.
        credit = torch.empty_like(outcomes)
        running = torch.zeros_like(outcomes[0])
        for decision in reversed(range(len(outcomes))):
            running = self.discount * self.trace_decay * running
            if decision >= start:
                running = running + surprise[decision - start]
            credit[decision] = running
        return surprise, credit

    def _learn(self, run, start, ratio=None, fair=None) -> None:
        """Apply the surprises since decision `start` to the traces of the whole run."""
        half, synapses, neurons = self.brain.half_size, self.brain.synapses, self.brain.neurons
        features = torch.stack(run["features"])
        surprise, credit = self._credit(
            torch.stack(run["rewards"]), features @ self.value, start)
        felt = credit
        if ratio is not None:
            # What already moved far enough in the wanted direction is left alone.
            felt = credit * ~(((ratio > 1 + CLIP) & (credit > 0)) | ((ratio < 1 - CLIP) & (credit < 0)))
        if fair is not None:
            felt = felt * fair * ratio.clamp(max=1)
        weighted = torch.stack(run["pushes"]) * felt[..., None, None]
        constants = torch.stack(run["constants"])
        constants = constants.transpose(1, 2)
        constant = constants @ self.mix if self.learns_speed else constants[..., self.speed_of]
        bias_change = torch.einsum("tbsn,tbn->n", weighted, constant)
        change = torch.zeros_like(synapses.strength)
        flat = weighted.reshape(-1, half).T
        for number, smooth in enumerate(torch.stack(run["sources"], 1)):
            if self.learns_speed:
                share = self.mix[number][self.target]
                if share.any():
                    total = flat @ smooth.reshape(-1, 2 * half)
                    change += share * total[self.target, self.source]
                continue
            chosen = self.speed_of[self.target] == number
            if chosen.any():
                total = flat @ smooth.reshape(-1, 2 * half)
                change[chosen] = total[self.target[chosen], self.source[chosen]]
        value_change = torch.einsum("tb,tbf->f", credit, features[:-1])
        size = self._blame_by_kind(run, features, start) if self.judge_neurons else None

        scale = 1 / surprise.numel()
        # `weight` may store a magnitude, so turn the change into a change of `strength`.
        facing = torch.where(synapses.sign == 0, 1.0, synapses.sign * synapses.strength.sign())
        synapses.strength.grad = -scale * change * facing
        neurons.bias.grad = -scale * bias_change
        if self.learns_speed:
            fraction = neurons.step_fraction
            speed_change = (weighted * torch.stack(run["speeds"])).sum((0, 1, 2))
            neurons.speed.grad = -scale * speed_change * fraction * (1 - fraction) * ~neurons._fixed
            speed_before = neurons.speed.clone()
        self.optimizer.param_groups[0]["lr"] = self.lr * self.alertness
        before = synapses.strength.clone(), neurons.bias.clone()
        self.optimizer.step()
        if size is not None:
            # Adam evens out constant factors, so blame has to scale the finished step.
            synapses.strength.copy_(before[0] + size[self.target] * (synapses.strength - before[0]))
            neurons.bias.copy_(before[1] + size * (neurons.bias - before[1]))
            if self.learns_speed:
                neurons.speed.copy_(speed_before + size * (neurons.speed - speed_before))
        if self.learns_speed:
            self._mix_speeds()
        self.value.grad = -scale * value_change
        self.value_optimizer.step()

    def _blame_by_kind(self, run, features: torch.Tensor, start: int) -> torch.Tensor:
        """Judge the neurons by every kind of reward, then update what is usual for each."""
        surprise, credit = self._credit(
            torch.stack(run["kinds"]), features @ self.usual.T, start)
        seen = features[start:-1]
        self.usual += _USUAL_RATE * torch.einsum(
            "tbk,tbf->kf", surprise, seen) / seen.square().sum()
        return self.blame(torch.stack(run["influence"]), credit)


def _slope(potential: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """Return how much each rate responds to its potential, with a small one below threshold."""
    silent = _SILENT_SLOPE * potential.clamp(max=0).exp()
    return torch.where(potential > 0, 1 - rate.square(), silent)
