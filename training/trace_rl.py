"""ArachNet's own learning rule: every connection learns from its trace and a surprise.

Its ingredients:
1. Trace. A connection is marked when its source was active, its target could still
   respond, and the target pushed toward the command that was then chosen. A silent neuron
   still responds a little, less the deeper it is silenced, so it can learn to speak again.
2. Message. After every command, a message runs back from the descending neurons and tells
   each neuron how much it argued for that command. It also runs back in time, through the
   last two decisions: a neuron leaks, so what it heard earlier still shapes its rate now.
   With the slope of silent neurons set to 0 this is backpropagation through time, truncated
   to two decisions.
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

The form follows reward-based e-prop (Bellec et al. 2020), adapted to rate neurons, but e-prop
sends no message back in time. Real brains are not known to replay their recent activity
backwards, or to send messages back along the same strengths; both are assumed.
"""

import os

import torch
from torch.distributions import Categorical

from core.connectivity import EYE_REGIONS, INPUT_REGIONS, arcuate_columns, learning_share
from core.network import BrainNetwork
from interfaces.motor import COMMANDS

from .arena import REWARD_KINDS
from .policy import BRAIN_STEPS, READ_STEPS, CommandReadout, as_drive, value_features


# A shift of this much reward per decision makes the brain fully alert.
_FULL_SHIFT = 0.15
_MIN_ALERTNESS = 0.05
# How strongly a neuron just below its threshold still responds to the message. The real slope
# there is 0, which would keep a silent neuron silent forever (as in e-prop).
_SILENT_SLOPE = 0.3
_BORED_CURIOSITY = 0.3
# Full marks for one decision. A brain is content only when it earns them all the time.
_PERFECT_REWARD = 1.0
# A region counts as entirely wrong once this share of its influence was wrong.
_FULL_REGION_ERROR = 0.8
# Learning speed of what is usual for each kind of reward.
_USUAL_RATE = 0.3
# Traces older than this many decisions have faded to about 2% and are dropped.
_TRACE_DECISIONS = 24
# Draft switch: "" (two decisions), "skip" (jump to the moment that mattered), "long" (whole run),
# "far" (two decisions as before, and what is left walks on through the whole run).
_REACH = os.environ.get("REACH", "")
# Draft switch: how much of its change a compass column shares with each neighboring column.
_NEAR = float(os.environ.get("NEAR", 0))
# Draft switch: how far a drawer pulls its strengths back after each batch of runs.
_DRAWER = float(os.environ.get("DRAWER", 0))
# Draft switch TRY: the least chance of every command while practicing. A command the brain never
# gives is never paid for either, so the brain cannot find out that it would have been right.
_TRY = float(os.environ.get("TRY", 0))


def try_neglected(chances: torch.Tensor) -> torch.Tensor:
    """Lift neglected commands to the least chance. Only practice does this, never scoring."""
    if not _TRY:
        return chances
    lifted = chances.clamp(min=_TRY)
    return lifted / lifted.sum(-1, keepdim=True)


class TraceRL:
    """Learn while playing: strengths change several times within a run.

    Traces carry over from one change to the next. They are computed from the stored pushes
    and source activity, without keeping one trace per connection and arena copy.
    """

    def __init__(self, brain: BrainNetwork, *, lr: float = 3e-3, value_lr: float = 0.03,
                 discount: float = 0.95, trace_decay: float = 0.9,
                 changes_per_run: int = 8, message_decisions: int = 2,
                 right_share: float = 0.3, judge_neurons: bool = True,
                 curiosity: float = 0.03, adapt_alertness: bool = True,
                 can_be_bored: bool = True, settles: bool = True):
        if changes_per_run < 1:
            raise ValueError("Learning needs at least one change per run")
        if message_decisions < 1:
            raise ValueError("The message needs to reach back through at least one decision")
        self.brain, self.readout = brain, CommandReadout(brain)
        self.discount, self.trace_decay = discount, trace_decay
        self.changes_per_run = changes_per_run
        self.message_steps = message_decisions * BRAIN_STEPS
        self.right_share, self.judge_neurons = right_share, judge_neurons
        self.lr, self.curiosity = lr, curiosity
        self.adapt_alertness, self.can_be_bored = adapt_alertness, can_be_bored
        self.alertness, self.usual_reward, self.boredom = 1.0, 0.0, 0.0
        # A brain that settles remembers how each lesson usually goes. It calms down in the
        # lessons that go well and stays alert in the others.
        self.settles, self.lessons = settles, {}
        self.drawers, self.matters = {}, {}
        self.may_learn = torch.as_tensor(learning_share(brain.regions))
        self.target, self.source = brain.synapses.index
        features = value_features(brain, brain.rest()).shape[-1]
        self.value = torch.zeros(features)
        self.usual = torch.zeros(len(REWARD_KINDS), features)
        self.optimizer = torch.optim.Adam(brain.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam([self.value], lr=value_lr)

    def message(
        self, chosen: torch.Tensor, slopes: list[torch.Tensor], rates: list[torch.Tensor],
        matrix: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tell each neuron how much it argued for the chosen command.

        `chosen` is the command minus what the brain would have done on average. `slopes`
        holds the recent brain steps and `rates` one step more, both oldest first. Walking
        back one step carries the message one connection further, while a neuron keeps the
        part that its potential would have carried over.

        Return the pushes on every neuron and the source rates they met, both shaped
        (steps, copies, 2, ...), and the influence of each neuron, (copies, 2, half).
        """
        half, leak = self.brain.half_size, self.brain.neurons.step_fraction
        start = torch.zeros_like(rates[-1])
        start[..., self.readout.region] = torch.einsum(
            "bc,csn->bsn", chosen, self.readout.weights) / READ_STEPS
        told, carried, influence = (torch.zeros_like(start) for _ in range(3))
        pushes, sources = [], []
        steps = list(zip(slopes, rates[:-1], rates[1:]))[-self.message_steps:]
        for back, (slope, before, after) in enumerate(reversed(steps)):
            # The command reads the average rate over the end of its own decision.
            heard = told + start if back < READ_STEPS else told
            influence += heard * after
            carried = carried + heard * slope
            push = leak * carried
            carried = carried - push
            pushes.append(push)
            sources.append(torch.cat((before, before.flip(1)), -1))
            sent = push @ matrix
            told = sent[..., :half] + sent[..., half:].flip(1)
        self.leftover = carried, told
        return torch.stack(pushes), torch.stack(sources), influence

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
        slopes, rates = [], [neurons.rate(potential)]
        self.far = {k: [] for k in ("left", "carried", "told", "source", "eyes", "slopes", "rates", "chosen")}
        self.far["rates"].append(rates[0])
        if self.settles:
            self.alertness, self.usual_reward = self.lessons.get(type(arena), (1.0, 0.0))
        run = {name: [] for name in (
            "pushes", "influence", "sources", "features", "rewards", "kinds")}
        learned, total = 0, 0.0
        learn_every = max(1, decisions // self.changes_per_run)
        curiosity = self.curiosity + _BORED_CURIOSITY * self.boredom

        for decision in range(decisions + 1):
            motion, detail, legs = as_drive(observation)
            external = torch.zeros_like(potential)
            external[..., brain.regions["motion_input"]] = motion
            external[..., brain.regions["detail_input"]] = detail
            external[..., brain.regions["leg_input"]] = legs
            for _ in range(BRAIN_STEPS):
                current = brain.synapses.current(matrix, rates[-1]) + external
                potential = neurons(potential, current)
                rates.append(neurons.rate(potential))
                slopes.append(_slope(potential, rates[-1]))
            if _REACH in ("long", "far"):
                self.far["slopes"] += slopes[-BRAIN_STEPS:]
                self.far["rates"] += rates[-BRAIN_STEPS:]
            if _REACH == "skip":
                before = torch.stack(rates[-BRAIN_STEPS - 1:-1]).mean(0)
                self.far["source"].append(torch.cat((before, before.flip(1)), -1))
                self.far["eyes"].append(torch.cat((motion, detail), -1).flatten(1))
                early = slopes[-self.message_steps - 1] if len(slopes) > self.message_steps else None
            slopes, rates = slopes[-self.message_steps - 1:], rates[-self.message_steps - 2:]
            mean_rate = torch.stack(rates[-BRAIN_STEPS:]).mean(0)
            run["features"].append(value_features(brain, mean_rate))
            if decision == decisions or decision - learned == learn_every:
                self._learn(run, learned)
                matrix = brain.synapses.matrix()
                dense = matrix.to_dense() if matrix.is_sparse else matrix
                learned = decision
            if decision == decisions:
                break
            logits = self.readout.logits(torch.stack(rates[-READ_STEPS:]).mean(0))
            # What counts is a command against what was tried on average. That is not the exact
            # policy gradient, in which a command the brain neglects would hardly count.
            policy = (Categorical(probs=try_neglected(logits.softmax(-1))) if _TRY
                      else Categorical(logits=logits))
            command = policy.sample()
            chosen = torch.nn.functional.one_hot(command, len(COMMANDS)) - policy.probs
            pushes, sources, influence = self.message(chosen, slopes, rates, dense)
            run["pushes"].append(pushes)
            run["sources"].append(sources)
            run["influence"].append(influence)
            self.far["chosen"].append(chosen)
            if _REACH == "far":
                for name, part in zip(("carried", "told"), self.leftover):
                    self.far[name].append(part)
            if _REACH == "skip":
                carried, told = self.leftover
                self.far["left"].append(
                    torch.zeros_like(carried) if early is None else carried + told * early)
            if decision >= _TRACE_DECISIONS:
                run["pushes"][decision - _TRACE_DECISIONS] = None
                run["sources"][decision - _TRACE_DECISIONS] = None
            observation, reward = arena.step(command.numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32)
            total += reward.mean().item()
            # Rarely chosen commands feel a little better, so no habit locks in early.
            run["rewards"].append(reward - curiosity * policy.log_prob(command))
            run["kinds"].append(torch.as_tensor(arena.kinds, dtype=torch.float32))
        self._judge_results(total / decisions)
        self.lessons[type(arena)] = self.alertness, self.usual_reward
        if _DRAWER:
            self._use_drawers(type(arena))
        return total

    def _use_drawers(self, lesson) -> None:
        """Keep the strengths of each lesson's best time and pull what matters back to them.

        Lessons are only told apart while learning: a brain that acts needs no lesson name.
        """
        parts = self.brain.synapses.strength, self.brain.neurons.bias
        matters = self.matters.pop("now")
        old = self.matters.get(lesson, matters)
        self.matters[lesson] = [0.8 * a + 0.2 * b for a, b in zip(old, matters)]
        best = self.drawers.get(lesson, (0.0,))[0]
        if self.usual_reward > best:
            self.drawers[lesson] = (self.usual_reward, [p.clone() for p in parts], self.matters[lesson])
        for i, part in enumerate(parts):
            pull = total = torch.zeros_like(part)
            for best, kept, need in self.drawers.values():
                # A lesson that never went well has nothing to protect.
                hold = min(1.0, best / _PERFECT_REWARD) * need[i] / (need[i] + need[i].mean() + 1e-20)
                pull, total = pull + hold * (kept[i] - part), total + hold
            part += _DRAWER * pull / total.clamp(min=1)

    def _judge_results(self, reward: float) -> None:
        """Compare the finished runs with what runs usually give."""
        shift = min(1.0, abs(reward - self.usual_reward) / _FULL_SHIFT)
        self.usual_reward += 0.2 * (reward - self.usual_reward)
        unmet = max(0.0, 1 - self.usual_reward / _PERFECT_REWARD)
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

    def _learn(self, run: dict[str, list[torch.Tensor]], start: int) -> None:
        """Apply the surprises since decision `start` to the traces of the whole run."""
        half, synapses, neurons = self.brain.half_size, self.brain.synapses, self.brain.neurons
        features = torch.stack(run["features"])
        surprise, credit = self._credit(
            torch.stack(run["rewards"]), features @ self.value, start)
        change, bias_change = 0.0, 0.0
        for decision in range(max(0, len(credit) - _TRACE_DECISIONS), len(credit)):
            weighted = run["pushes"][decision] * credit[decision][:, None, None]
            sources = run["sources"][decision].reshape(-1, 2 * half)
            change = change + weighted.reshape(-1, half).T @ sources
            bias_change = bias_change + weighted.sum((0, 1, 2))
        if _REACH == "skip":
            more, more_bias = self._skip(credit)
            change, bias_change = change + more, bias_change + more_bias
        elif _REACH == "far":
            more, more_bias = self._walk_on(credit)
            change, bias_change = change + more, bias_change + more_bias
        elif _REACH == "long":
            change, bias_change = self._whole_run(credit)
        if _NEAR:
            change = self._share_with_neighbors(change)
        value_change = torch.einsum("tb,tbf->f", credit, features[:-1])
        size = self._blame_by_kind(run, features, start) if self.judge_neurons else 1.0
        size = size * self.may_learn

        scale = 1 / surprise.numel()
        # `weight` may store a magnitude, so turn the change into a change of `strength`.
        facing = torch.where(synapses.sign == 0, 1.0, synapses.sign * synapses.strength.sign())
        synapses.strength.grad = -scale * change[self.target, self.source] * facing
        neurons.bias.grad = -scale * bias_change
        if _DRAWER:
            seen = self.matters.get("now", (0.0, 0.0))
            self.matters["now"] = [a + p.grad.square() for a, p in zip(seen, (synapses.strength, neurons.bias))]
        self.optimizer.param_groups[0]["lr"] = self.lr * self.alertness
        before = synapses.strength.clone(), neurons.bias.clone()
        self.optimizer.step()
        # Adam evens out constant factors, so blame has to scale the finished step.
        synapses.strength.copy_(before[0] + size[self.target] * (synapses.strength - before[0]))
        neurons.bias.copy_(before[1] + size * (neurons.bias - before[1]))
        self.value.grad = -scale * value_change
        self.value_optimizer.step()

    def _skip(self, credit: torch.Tensor):
        """Carry what the short message could not deliver straight back in time.

        Each neuron's own remaining message jumps in full to the moment its copy last saw a
        large change, and the decisions in between share half as much.
        """
        half, count = self.brain.half_size, len(credit)
        reach = self.message_steps // BRAIN_STEPS
        left = torch.stack(self.far["left"][:count]) * credit[..., None, None]
        eyes = torch.stack(self.far["eyes"][:count])
        jump = torch.zeros(count, eyes.shape[1])
        jump[1:] = (eyes[1:] - eyes[:-1]).norm(dim=-1)
        weight = torch.zeros(count, count, eyes.shape[1])
        copies = torch.arange(eyes.shape[1])
        for late in range(reach, count):
            seen = late - reach + 1  # decisions the short message did not reach
            big = jump[:seen] >= 0.5 * jump[:seen].amax(0).clamp(min=1e-6)
            order = torch.arange(seen)[:, None]
            moment = torch.where(big, order, -1).amax(0)
            # The last decision before the change is what there was to remember.
            moment = torch.where(moment < 1, 0, moment - 1)
            weight[late, :seen] = torch.where(order > moment, 0.5 / (seen - 1 - moment).clamp(min=1), 0.0)
            weight[late, moment, copies] = 1.0
        push = torch.einsum("lkb,lbsn->kbsn", weight, left)
        push = push * self.brain.neurons.step_fraction * BRAIN_STEPS
        sources = torch.stack(self.far["source"][:count])
        return push.reshape(-1, half).T @ sources.reshape(-1, 2 * half), push.sum((0, 1, 2))

    def _share_with_neighbors(self, change: torch.Tensor) -> torch.Tensor:
        """Let the arcuate columns next to a column learn half of what it learns.

        A neighbor learns the same thing turned by one column: links between columns move at
        both ends. The eyes reach only their own column, so those links are left alone.
        """
        half, here = self.brain.half_size, self.brain.regions["arcuate_body"]
        count = here.stop - here.start
        column = torch.as_tensor(arcuate_columns(count))
        # ring[r] lists the neurons of column r around the body, left side first: 0-7 on the
        # same side from front to back, 8-15 on the other side from back to front.
        same = torch.stack([torch.nonzero(column == c)[:, 0] for c in range(8)]) + here.start
        ring = torch.cat((same, same.flip(0) + half))
        mirror = torch.arange(2 * half).roll(half)

        def blend(x, *dims):
            sides = sum(x.roll([k] * len(dims), dims) for k in (-1, 1))
            return (x + _NEAR * sides) / (1 + 2 * _NEAR)

        out = change.clone()
        others = torch.ones(half, dtype=bool)
        others[here] = False
        # From the columns to other regions.
        out[:, ring] = blend(change[:, ring], 1)
        # Into the columns, around the whole ring: the right side mirrors the left.
        whole = torch.cat((change[same], change[same.flip(0)][..., mirror]))
        plain = others.clone()
        for name in EYE_REGIONS:
            plain[self.brain.regions[name]] = False
        plain = plain.repeat(2)
        into = out[same]
        into[..., plain] = blend(whole[..., plain], 0)[:8]
        between = blend(whole[..., ring], 0, 2)[:8]
        into[..., ring] = between
        out[same] = into
        return out

    def _walk_on(self, credit: torch.Tensor):
        """Carry what is left of every short message on through the rest of the run, in one walk.

        Out here a silent neuron is really deaf. The small response that lets silent neurons
        learn would otherwise multiply the message about a thousandfold over a few seconds.
        """
        half, leak = self.brain.half_size, self.brain.neurons.step_fraction
        matrix = self.brain.synapses.matrix()
        matrix = matrix.to_dense() if matrix.is_sparse else matrix
        rates, reach = self.far["rates"], self.message_steps // BRAIN_STEPS
        told = carried = torch.zeros_like(rates[0])
        change, bias_change = torch.zeros(half, 2 * half), torch.zeros(half)
        for decision in reversed(range(len(credit) - reach)):
            weight = credit[decision + reach][:, None, None]
            carried = carried + weight * self.far["carried"][decision + reach]
            told = told + weight * self.far["told"][decision + reach]
            for step in reversed(range(decision * BRAIN_STEPS, (decision + 1) * BRAIN_STEPS)):
                after = rates[step + 1]
                carried = carried + told * torch.where(after > 0, 1 - after.square(), 0.0)
                push = leak * carried
                carried = carried - push
                source = torch.cat((rates[step], rates[step].flip(1)), -1)
                change = change + push.reshape(-1, half).T @ source.reshape(-1, 2 * half)
                bias_change = bias_change + push.sum((0, 1))
                sent = push @ matrix
                told = sent[..., :half] + sent[..., half:].flip(1)
        return change, bias_change

    def _whole_run(self, credit: torch.Tensor):
        """Walk back once through the run so far, picking up every command's message."""
        half, leak = self.brain.half_size, self.brain.neurons.step_fraction
        matrix = self.brain.synapses.matrix()
        matrix = matrix.to_dense() if matrix.is_sparse else matrix
        slopes, rates = self.far["slopes"], self.far["rates"]
        told = carried = torch.zeros_like(rates[0])
        pushes, sources = [], []
        for decision in reversed(range(len(credit))):
            start = torch.zeros_like(rates[0])
            start[..., self.readout.region] = torch.einsum(
                "bc,csn->bsn", self.far["chosen"][decision] * credit[decision][:, None],
                self.readout.weights) / BRAIN_STEPS
            for step in reversed(range(decision * BRAIN_STEPS, (decision + 1) * BRAIN_STEPS)):
                carried = carried + (told + start) * slopes[step]
                push = leak * carried
                carried = carried - push
                pushes.append(push)
                sources.append(torch.cat((rates[step], rates[step].flip(1)), -1))
                sent = push @ matrix
                told = sent[..., :half] + sent[..., half:].flip(1)
        pushes, sources = torch.stack(pushes), torch.stack(sources)
        return pushes.reshape(-1, half).T @ sources.reshape(-1, 2 * half), pushes.sum((0, 1, 2))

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
