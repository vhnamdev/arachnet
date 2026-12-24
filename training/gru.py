"""An ordinary recurrent network (GRU) with as many trained numbers as the brain."""

import torch

from core.connectivity import INPUT_REGIONS
from core.network import BrainNetwork
from interfaces.motor import COMMANDS

from .ppo import PPO


class GRUPolicy(torch.nn.Module):
    """Both sides' sensory drive goes in; a score per command and the value come out."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.gru = torch.nn.GRU(inputs, hidden, batch_first=True)
        self.command = torch.nn.Linear(hidden, len(COMMANDS))
        self.value = torch.nn.Linear(hidden, 1)
        # Start without a preferred command and without expecting any reward.
        torch.nn.init.normal_(self.command.weight, std=0.01)
        for zero in (self.command.bias, self.value.weight, self.value.bias):
            torch.nn.init.zeros_(zero)

    def forward(self, motion, detail, legs, state=None):
        """Read (copies, decisions, 2, neurons) and return logits, values and the state."""
        seen, state = self.gru(torch.cat((motion, detail, legs), -1).flatten(2), state)
        return self.command(seen), self.value(seen)[..., 0], state


class PPOGRU(PPO):
    """The PPO baseline with a GRU in place of the brain, which only sets the size."""

    def __init__(self, brain: BrainNetwork, **settings):
        super().__init__(brain, **settings)
        inputs = 2 * sum(brain.input_size(name) for name in INPUT_REGIONS)
        budget = sum(part.numel() for part in brain.parameters())
        hidden = 1
        while _size(inputs, hidden + 1) <= budget:
            hidden += 1
        self.policy = GRUPolicy(inputs, hidden)
        self.act = gru_act(self.policy)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.optimizer.defaults["lr"])

    def _run(self, motion, detail, legs):
        return self.policy(motion, detail, legs)[:2]


def gru_act(policy: GRUPolicy):
    """Return a function from one drive and the network's state to logits and the next state."""
    def act(drive, state):
        logits, _, state = policy(*(part[:, None] for part in drive), state)
        return logits[:, 0], state

    return act


def _size(inputs: int, hidden: int) -> int:
    recurrent = 3 * (hidden * (inputs + hidden) + 2 * hidden)
    return recurrent + (hidden + 1) * (len(COMMANDS) + 1)
