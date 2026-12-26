"""An ordinary recurrent network (GRU) with as many trained numbers as the brain."""

import copy
import os

import torch

from core.connectivity import INPUT_REGIONS
from core.network import BrainNetwork
from interfaces.motor import COMMANDS

from .policy import READ_STEPS, hold
from .ppo import PPO


class GRUPolicy(torch.nn.Module):
    """Both sides' sensory drive goes in; a score per command and the value come out."""

    def __init__(self, inputs: int, hidden: int, compass: BrainNetwork | None = None):
        super().__init__()
        self.compass = compass
        self.gru = torch.nn.GRU(inputs, hidden, batch_first=True)
        self.command = torch.nn.Linear(hidden, len(COMMANDS))
        self.value = torch.nn.Linear(hidden, 1)
        # Start without a preferred command and without expecting any reward.
        torch.nn.init.normal_(self.command.weight, std=0.01)
        for zero in (self.command.bias, self.value.weight, self.value.bias):
            torch.nn.init.zeros_(zero)

    def forward(self, motion, detail, legs, state=None):
        """Read (copies, decisions, 2, neurons) and return logits, values and the state.

        With a compass, `legs` already carries its reading (see `with_compass`).
        """
        seen, state = self.gru(torch.cat((motion, detail, legs), -1).flatten(2), state)
        return self.command(seen), self.value(seen)[..., 0], state

    @torch.no_grad()
    def with_compass(self, motion, detail, legs, potential=None):
        """Append what the brain's inborn compass shows after each decision to the leg drive."""
        steps = hold(motion[:, 0]).shape[1]
        rates, potential = self.compass(
            *(part.repeat_interleave(steps, 1) for part in (motion, detail, legs)), potential)
        shown = rates[..., self.compass.regions["arcuate_body"]].unflatten(1, (-1, steps))
        return torch.cat((legs, shown[:, :, -READ_STEPS:].mean(2)), -1), potential


class PPOGRU(PPO):
    """The PPO baseline with a GRU in place of the brain, which only sets the size."""

    def __init__(self, brain: BrainNetwork, **settings):
        super().__init__(brain, **settings)
        inputs = 2 * sum(brain.input_size(name) for name in INPUT_REGIONS)
        budget = sum(part.numel() for part in brain.parameters())
        hidden = 1
        while _size(inputs, hidden + 1) <= budget:
            hidden += 1
        # Draft HIDDEN: the budget leaves only 20 units, because most numbers go into reading the
        # 208 input neurons. A larger GRU shows whether that is what holds the baseline back.
        hidden = int(os.environ.get("HIDDEN", hidden))
        # Draft GRU_COMPASS=on: the GRU also reads the brain's inborn compass, so that a lead of
        # the brain cannot come from the compass alone. Its size stays the same; the readings
        # come on top of the budget.
        compass = None
        if os.environ.get("GRU_COMPASS") == "on":
            if os.environ.get("COMPASS") != "fixed" or os.environ.get("QUIET") != "on":
                raise ValueError("GRU_COMPASS needs COMPASS=fixed and QUIET=on")
            compass = copy.deepcopy(brain).requires_grad_(False)
            region = brain.regions["arcuate_body"]
            inputs += 2 * (region.stop - region.start)
        self.policy = GRUPolicy(inputs, hidden, compass)
        self.act = gru_act(self.policy)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.optimizer.defaults["lr"])

    def prepare(self, motion, detail, legs):
        if self.policy.compass is not None:
            legs, _ = self.policy.with_compass(motion, detail, legs)
        return motion, detail, legs

    def _run(self, motion, detail, legs):
        return self.policy(motion, detail, legs)[:2]


def gru_act(policy: GRUPolicy):
    """Return a function from one drive and the network's state to logits and the next state."""
    def act(drive, state):
        motion, detail, legs = (part[:, None] for part in drive)
        if policy.compass is None:
            logits, _, state = policy(motion, detail, legs, state)
            return logits[:, 0], state
        memory, potential = (None, None) if state is None else state
        legs, potential = policy.with_compass(motion, detail, legs, potential)
        logits, _, memory = policy(motion, detail, legs, memory)
        return logits[:, 0], (memory, potential)

    return act


def _size(inputs: int, hidden: int) -> int:
    recurrent = 3 * (hidden * (inputs + hidden) + 2 * hidden)
    return recurrent + (hidden + 1) * (len(COMMANDS) + 1)
