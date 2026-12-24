"""PPO baseline (Schulman et al. 2017) that trains the same brain by backpropagation."""

import torch
from torch.distributions import Categorical

from core.network import BrainNetwork

from .memory import Keeper
from .policy import CommandReadout, as_drive, hold, value_features


class PPO:
    def __init__(self, brain: BrainNetwork, *, lr: float = 3e-3, discount: float = 0.95,
                 trace_decay: float = 0.9, clip: float = 0.2, entropy: float = 0.01,
                 epochs: int = 4, minibatches: int = 2):
        self.brain, self.readout = brain, CommandReadout(brain)
        self.policy = brain
        self.discount, self.trace_decay = discount, trace_decay
        self.clip, self.entropy = clip, entropy
        self.epochs, self.minibatches = epochs, minibatches
        self.value = torch.nn.Linear(value_features(brain, brain.rest()).shape[-1], 1, bias=False)
        torch.nn.init.zeros_(self.value.weight)
        self.optimizer = torch.optim.Adam([*brain.parameters(), *self.value.parameters()], lr=lr)

    def _run(self, motion, detail):
        """Replay (copies, decisions, 2, neurons) and return logits and values."""
        steps = hold(motion[:, 0]).shape[1]
        rates, _ = self.brain(motion.repeat_interleave(steps, 1),
                              detail.repeat_interleave(steps, 1))
        mean = rates.unflatten(1, (-1, steps)).mean(2)
        return self.readout.logits(mean), self.value(value_features(self.brain, mean))[..., 0]

    def act(self, drive, state):
        """Return logits for one decision and the state that continues the run."""
        rates, state = self.brain(*map(hold, drive), state)
        return self.readout.logits(rates.mean(1)), state

    def update(self, arena, decisions: int) -> float:
        """Collect one run per arena copy, then improve the brain on it."""
        if not hasattr(self, "keeper"):
            strengths = [p for p in self.policy.parameters() if p.dim() > 1]
            if self.policy is self.brain:
                strengths = [self.brain.synapses.strength]
            self.keeper = Keeper(self.optimizer.param_groups[0]["params"], strengths)
        self.keeper.start(type(arena))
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
            motion, detail = (torch.stack(parts, 1) for parts in zip(*drives))
            command, reward = torch.stack(commands, 1), torch.stack(rewards, 1)
            logits, value = self._run(motion, detail)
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
                logits, value = self._run(motion[part], detail[part])
                policy = Categorical(logits=logits)
                ratio = (policy.log_prob(command[part]) - before[part]).exp()
                gain = torch.minimum(
                    ratio * advantage[part],
                    ratio.clamp(1 - self.clip, 1 + self.clip) * advantage[part])
                loss = (0.5 * (value - goal[part]).square().mean() - gain.mean()
                        - self.entropy * policy.entropy().mean())
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.keeper.before()
                self.optimizer.step()
                self.keeper.after()
        return reward.sum(1).mean().item()
