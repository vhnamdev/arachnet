"""ArachNet's own learning rule: every connection learns from its trace and a surprise.

These ingredients replace backpropagation through time:
1. Trace. A connection is marked when its source was active, its target could still
   respond, and the target pushed toward the command that was then chosen.
2. Surprise. One broadcast number says whether things went better than expected.
3. Blame. Every message carries the ID of its region, so each region is judged on its own:
   a region that was wrong changes fully and a region that was right only slightly.
4. Alertness. While whole runs keep turning out as usual, every change gets smaller. When
   results shift, for better or worse, changes grow again (Pearce and Hall 1980).
5. Boredom. When results stay poor and nothing changes, rare commands feel better and
   regions that were right are strengthened as much as wrong ones are corrected.
   Otherwise a lucky good try fades before it becomes a habit.
6. Change = trace x surprise x blame x alertness.

The form follows reward-based e-prop (Bellec et al. 2020), adapted to rate neurons. Two
surprise signals are kept apart: reward teaches the arcuate body and action selection,
danger teaches the mushroom body path. That split is assumed; crickets signal reward and
punishment with different transmitters, and nothing equivalent was found for spiders.
"""

import torch
from torch.distributions import Categorical

from core.connectivity import INPUT_REGIONS
from core.network import BrainNetwork
from interfaces.motor import COMMANDS

from .policy import BRAIN_STEPS, CommandReadout, as_drive, value_features


SIGNALS = ("reward", "danger")
# A shift of this much reward per decision makes the brain fully alert.
_FULL_SHIFT = 0.15
_MIN_ALERTNESS = 0.05
# Reward per decision that satisfies the brain. It depends on the lesson.
_SATISFYING_REWARD = 0.6
_FULL_BOREDOM = 0.15
_BORED_CURIOSITY = 0.3
_DANGER_REGIONS = ("mushroom_cells", "mushroom_output")


class TraceRL:
    """Learn while playing: strengths change every `learn_every` decisions within a run.

    Traces carry over from one change to the next. They are computed from the stored pushes
    and source activity, which gives exactly what each connection would collect moment by
    moment, without keeping one trace per connection and arena copy.
    """

    def __init__(self, brain: BrainNetwork, *, lr: float = 3e-3, value_lr: float = 0.03,
                 discount: float = 0.95, trace_decay: float = 0.9,
                 learn_every: int = 5, right_share: float = 0.3,
                 judge_regions: bool = True, curiosity: float = 0.03,
                 adapt_alertness: bool = True, can_be_bored: bool = True):
        if learn_every < 1:
            raise ValueError("Learning needs at least one decision between changes")
        self.brain, self.readout = brain, CommandReadout(brain)
        self.discount, self.trace_decay = discount, trace_decay
        self.learn_every, self.judge_regions = learn_every, judge_regions
        self.right_share, self.curiosity = right_share, curiosity
        self.lr, self.adapt_alertness = lr, adapt_alertness
        self.can_be_bored = can_be_bored
        self.alertness, self.usual_reward, self.boredom = 1.0, 0.0, 0.0
        half, regions = brain.half_size, brain.regions
        self.target, self.source = brain.synapses.index
        # Sources are smoothed at the speed of their target, so keep one copy per speed.
        self.speeds, self.speed_of = torch.unique(
            brain.neurons.step_fraction, return_inverse=True)

        danger = torch.zeros(half, dtype=torch.bool)
        for name in _DANGER_REGIONS:
            danger[regions[name]] = True
        # The signal follows the pathway: descending inputs learn with their source.
        onto_descending = self.target >= regions["descending"].start
        self.synapse_signal = torch.where(
            onto_descending, danger[self.source % half], danger[self.target]).long()
        self.bias_signal = danger.long()

        # Region number of each neuron, used to follow links toward the output only.
        self.stage = torch.empty(half, dtype=torch.long)
        for number, region in enumerate(sorted(regions.values(), key=lambda r: r.start)):
            self.stage[region] = number
        # Sensory regions only pass on what the eyes report, so they never take blame.
        self.blamed = torch.ones(int(self.stage.max()) + 1, dtype=torch.bool)
        for name in INPUT_REGIONS:
            self.blamed[self.stage[regions[name].start]] = False
        self.value = torch.zeros(len(SIGNALS), value_features(brain, brain.rest()).shape[-1])
        self.optimizer = torch.optim.Adam(brain.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam([self.value], lr=value_lr)

    def command_feedback(self) -> torch.Tensor:
        """Return how each neuron is told which command was chosen: (commands, 2, half).

        The message travels back along the forward connections, one region at a time. It
        carries the ID of the region that sent it, so a receiver puts every sender on the
        same scale instead of hearing only the loudest one. Real brains are not known to
        send messages back along the same strengths; this is an assumption.
        """
        region = self.readout.region
        half = self.brain.half_size
        out = self.brain.neurons.bias.new_zeros(len(COMMANDS), 2, half)
        out[..., region] = self.readout.weights
        matrix = self.brain.synapses.matrix()
        matrix = matrix.to_dense() if matrix.is_sparse else matrix
        last = int(self.stage.max())
        for receiver in range(last - 1, -1, -1):
            mine = self.stage == receiver
            messages = []
            for sender in range(receiver + 1, last + 1):
                theirs = self.stage == sender
                back = out[..., theirs] @ matrix[theirs]
                message = (back[..., :half] + back[..., half:].flip(1))[..., mine]
                size = message.square().mean().sqrt()
                if size > 0:
                    messages.append(message / size)
            if messages:
                out[..., mine] = torch.stack(messages).sum(0)
        return out

    def region_support(self, told: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        """Return how far each region argued for the chosen command: (copies, regions).

        1 means its activity matched the message it got back, and -1 the exact opposite.
        """
        out = told.new_zeros(len(told), len(self.blamed))
        for region in self.blamed.nonzero()[:, 0].tolist():
            mine = self.stage == region
            message, active = told[..., mine].flatten(1), rate[..., mine].flatten(1)
            out[:, region] = torch.nn.functional.cosine_similarity(message, active)
        return out

    def region_blame(self, support: torch.Tensor, credit: torch.Tensor) -> torch.Tensor:
        """Return how much each region changes, 1 for the region that was most wrong.

        A region was wrong if it argued for a command that turned out worse than expected,
        or against one that turned out better. A region that was right still changes a
        little: when only mistakes teach, every command loses strength until all fall silent.
        """
        if not self.judge_regions:
            return torch.ones_like(support)
        wrong = -credit.sign()[..., None] * support
        eager = min(1.0, self.boredom / _FULL_BOREDOM)
        right_share = self.right_share + (1 - self.right_share) * eager
        change = wrong.clamp(min=0) - right_share * wrong.clamp(max=0)
        return change / change.amax(-1, keepdim=True).clamp(min=1e-6)

    @torch.no_grad()
    def update(self, arena, decisions: int) -> float:
        """Learn while playing one run per arena copy and return the mean reward per run."""
        brain, neurons, half = self.brain, self.brain.neurons, self.brain.half_size
        feedback, matrix = self.command_feedback(), brain.synapses.matrix()
        observation = arena.reset()
        potential = brain.rest(arena.copies)
        smoothed = potential.new_zeros(len(self.speeds), arena.copies, 2, 2 * half)
        bias_smoothed = potential.new_zeros(len(self.speeds))
        speeds = self.speeds[:, None, None, None]
        pushes, sources, constants, features, outcomes, supports = ([] for _ in range(6))
        learned, total = 0, 0.0
        curiosity = self.curiosity + _BORED_CURIOSITY * self.boredom

        for decision in range(decisions + 1):
            motion, detail = as_drive(observation)
            external = torch.zeros_like(potential)
            external[..., brain.regions["motion_input"]] = motion
            external[..., brain.regions["detail_input"]] = detail
            mean_rate, mean_slope = torch.zeros_like(potential), torch.zeros_like(potential)
            mean_smoothed = torch.zeros_like(smoothed)
            for _ in range(BRAIN_STEPS):
                rate = neurons.rate(potential)
                smoothed += speeds * (torch.cat((rate, rate.flip(1)), -1) - smoothed)
                bias_smoothed += self.speeds * (1 - bias_smoothed)
                potential = neurons(potential, brain.synapses.current(matrix, rate) + external)
                rate = neurons.rate(potential)
                mean_rate += rate / BRAIN_STEPS
                mean_slope += (1 - rate.square()) * (potential > 0) / BRAIN_STEPS
                mean_smoothed += smoothed / BRAIN_STEPS
            features.append(value_features(brain, mean_rate))
            if decision == decisions or decision - learned == self.learn_every:
                self._learn(pushes, sources, constants, features, outcomes, supports,
                            learned)
                feedback, matrix = self.command_feedback(), brain.synapses.matrix()
                learned = decision
            if decision == decisions:
                break
            policy = Categorical(logits=self.readout.logits(mean_rate))
            command = policy.sample()
            chosen = torch.nn.functional.one_hot(command, len(COMMANDS)) - policy.probs
            told = torch.einsum("bc,csn->bsn", chosen, feedback)
            pushes.append(told * mean_slope)
            supports.append(self.region_support(told, mean_rate))
            sources.append(mean_smoothed)
            constants.append(bias_smoothed.clone())
            observation, reward = arena.step(command.numpy())
            reward = torch.as_tensor(reward, dtype=torch.float32)
            total += reward.mean().item()
            # Rarely chosen commands feel a little better, so no habit locks in early.
            reward = reward - curiosity * policy.log_prob(command)
            outcomes.append(torch.stack((reward, torch.zeros_like(reward)), 1))
        self._judge_results(total / decisions)
        return total

    def _judge_results(self, reward: float) -> None:
        """Compare the finished runs with what runs usually give."""
        shift = min(1.0, abs(reward - self.usual_reward) / _FULL_SHIFT)
        self.usual_reward += 0.2 * (reward - self.usual_reward)
        self._adjust_alertness(shift)
        if self.can_be_bored:
            unmet = max(0.0, 1 - self.usual_reward / _SATISFYING_REWARD)
            self.boredom = 0.7 * self.boredom + 0.3 * unmet * (1 - shift)

    def _adjust_alertness(self, shift: float) -> None:
        if self.adapt_alertness:
            self.alertness = max(_MIN_ALERTNESS, 0.7 * self.alertness + 0.3 * shift)

    def _learn(self, pushes, sources, constants, features, outcomes, supports,
               start: int) -> None:
        """Apply the surprises since decision `start` to the traces of the whole run."""
        half, synapses, neurons = self.brain.half_size, self.brain.synapses, self.brain.neurons
        features = torch.stack(features)
        expected = features[start:] @ self.value.T
        # Surprise: what came, plus what is expected now, minus what was expected before.
        surprise = (torch.stack(outcomes[start:]) + self.discount * expected[1:]
                    - expected[:-1])
        # A fading trace meets later surprises too, each one weighted by the fading.
        credit = surprise.new_empty(len(outcomes), *surprise.shape[1:])
        running = torch.zeros_like(surprise[0])
        for decision in reversed(range(len(outcomes))):
            running = self.discount * self.trace_decay * running
            if decision >= start:
                running = running + surprise[decision - start]
            credit[decision] = running

        push, constant = torch.stack(pushes), torch.stack(constants)[:, self.speed_of]
        source = torch.stack(sources, 1)
        change = torch.zeros_like(synapses.strength)
        bias_change = torch.zeros_like(neurons.bias)
        for signal in range(len(SIGNALS)):
            if not credit[..., signal].any():
                continue
            blame = self.region_blame(torch.stack(supports), credit[..., signal])
            weighted = push * (credit[..., signal, None] * blame[..., self.stage])[:, :, None]
            mine = self.bias_signal == signal
            bias_change[mine] = torch.einsum("tbsn,tn->n", weighted, constant)[mine]
            for number, smooth in enumerate(source):
                chosen = (self.synapse_signal == signal) & (
                    self.speed_of[self.target] == number)
                if chosen.any():
                    total = weighted.reshape(-1, half).T @ smooth.reshape(-1, 2 * half)
                    change[chosen] = total[self.target[chosen], self.source[chosen]]
        value_change = torch.einsum("tbk,tbf->kf", credit, features[:-1])

        scale = 1 / surprise[..., 0].numel()
        # `weight` may store a magnitude, so turn the change into a change of `strength`.
        facing = torch.where(synapses.sign == 0, 1.0, synapses.sign * synapses.strength.sign())
        synapses.strength.grad = -scale * change * facing
        neurons.bias.grad = -scale * bias_change
        self.optimizer.param_groups[0]["lr"] = self.lr * self.alertness
        self.optimizer.step()
        self.value.grad = -scale * value_change
        self.value_optimizer.step()
