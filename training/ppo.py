"""PPO baseline (Schulman et al. 2017) that trains the same brain by backpropagation."""

import torch
from torch.distributions import Categorical

from core.connectivity import learning_share
from core.network import BrainNetwork

from .policy import READ_STEPS, CommandReadout, as_drive, brain_act, hold, value_features


class PPO:
    def __init__(self, brain: BrainNetwork, *, lr: float = 3e-3, discount: float = 0.95,
                 trace_decay: float = 0.9, clip: float = 0.2, entropy: float = 0.01,
                 epochs: int = 4, minibatches: int = 2):
        self.brain, self.readout = brain, CommandReadout(brain)
        # The network that is trained is also the one that chooses commands while playing.
        self.policy, self.act = brain, brain_act(brain)
        self.may_learn = torch.as_tensor(learning_share(brain.regions))
        self.discount, self.trace_decay = discount, trace_decay
        self.clip, self.entropy = clip, entropy
        self.epochs, self.minibatches = epochs, minibatches
        self.value = torch.nn.Linear(value_features(brain, brain.rest()).shape[-1], 1, bias=False)
        torch.nn.init.zeros_(self.value.weight)
        self.optimizer = torch.optim.Adam([*brain.parameters(), *self.value.parameters()], lr=lr)

    def _run(self, motion, detail, legs):
        """Replay (copies, decisions, 2, neurons) and return logits and values."""
        steps = hold(motion[:, 0]).shape[1]
        rates, _ = self.brain(motion.repeat_interleave(steps, 1),
                              detail.repeat_interleave(steps, 1),
                              legs.repeat_interleave(steps, 1))
        rates = rates.unflatten(1, (-1, steps))
        mean, late = rates.mean(2), rates[:, :, -READ_STEPS:].mean(2)
        return self.readout.logits(late), self.value(value_features(self.brain, mean))[..., 0]

    def prepare(self, motion, detail, legs):
        """What is replayed while learning; a baseline may add an unlearned reading here."""
        return motion, detail, legs

    def update(self, arena, decisions: int) -> float:
        """Collect one run per arena copy, then improve the brain on it."""
        drives, commands, rewards, state = [], [], [], None
        observation = arena.reset()
        with torch.no_grad():
            for _ in range(decisions):
                drives.append(as_drive(observation))
                logits, state = self.act(drives[-1], state)
                command = Categorical(logits=logits).sample()
                observation, reward = arena.step(command.numpy())
                commands.append(command)
                rewards.append(torch.as_tensor(reward, dtype=torch.float32))
            motion, detail, legs = self.prepare(*(torch.stack(parts, 1) for parts in zip(*drives)))
            command, reward = torch.stack(commands, 1), torch.stack(rewards, 1)
            logits, value = self._run(motion, detail, legs)
            before = Categorical(logits=logits).log_prob(command)
            # The run is cut off rather than finished, so its last value stands for the rest.
            following = torch.cat((value[:, 1:], value[:, -1:]), 1)
            surprise = reward + self.discount * following - value
            advantage, running = torch.empty_like(surprise), 0.0
            for step in reversed(range(decisions)):
                running = surprise[:, step] + self.discount * self.trace_decay * running
                advantage[:, step] = running
            goal = advantage + value
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)

        for _ in range(self.epochs):
            for part in torch.randperm(len(command)).chunk(self.minibatches):
                logits, value = self._run(motion[part], detail[part], legs[part])
                policy = Categorical(logits=logits)
                ratio = (policy.log_prob(command[part]) - before[part]).exp()
                gain = torch.minimum(
                    ratio * advantage[part],
                    ratio.clamp(1 - self.clip, 1 + self.clip) * advantage[part])
                loss = (0.5 * (value - goal[part]).square().mean() - gain.mean()
                        - self.entropy * policy.entropy().mean())
                self.optimizer.zero_grad()
                loss.backward()
                if self.policy is self.brain:
                    # What our own rule may not change stays as it was born here as well.
                    synapses, neurons = self.brain.synapses, self.brain.neurons
                    synapses.strength.grad *= self.may_learn[synapses.index[0]]
                    neurons.bias.grad *= self.may_learn
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
        return reward.sum(1).mean().item()
