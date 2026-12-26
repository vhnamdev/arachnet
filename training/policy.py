"""Run a brain in many arenas at once and choose commands from its descending neurons."""

import os

import numpy as np
import torch

from core.connectivity import INPUT_REGIONS
from core.network import BrainNetwork
from interfaces.motor import MotorDecoder
from interfaces.sensory import SensoryEncoder

from .arena import DECISION_S


BRAIN_STEPS = int(os.environ.get("STEPS", 5))  # draft switch: 10 is a step of 20 ms
# Draft READ: how many brain steps at the end of a decision the command is read from. A reading
# needs four steps to reach the descending neurons, so an average over all five answers mostly
# to the reading before.
READ_STEPS = int(os.environ.get("READ", BRAIN_STEPS))
# A lower value explores less. Scores are differences between rates of 0 to 1.
TEMPERATURE = 0.10


def make_brain(wiring, seed: int) -> BrainNetwork:
    return BrainNetwork(wiring, dt=DECISION_S / BRAIN_STEPS, seed=seed)


def make_encoder(brain: BrainNetwork) -> SensoryEncoder:
    return SensoryEncoder(*(brain.input_size(name) for name in INPUT_REGIONS))


def as_drive(observation: dict[str, np.ndarray]) -> list[torch.Tensor]:
    """Return each region's drive as (copies, 2 sides, neurons)."""
    return [torch.as_tensor(observation[name], dtype=torch.float32) for name in INPUT_REGIONS]


def hold(drive: torch.Tensor) -> torch.Tensor:
    """Repeat one observation for every brain step until the next decision."""
    return drive[:, None].expand(-1, BRAIN_STEPS, -1, -1)


class CommandReadout:
    """The fixed scores of `MotorDecoder`, for whole batches."""

    def __init__(self, brain: BrainNetwork):
        region = brain.regions["descending"]
        self.region = region
        weights = MotorDecoder().readout(region.stop - region.start)
        self.weights = torch.tensor(weights, dtype=torch.float32)

    def logits(self, mean_rates: torch.Tensor) -> torch.Tensor:
        """Map (..., 2 sides, half size) rates to unnormalized log probabilities."""
        drives = torch.einsum("csn,...sn->...c", self.weights, mean_rates[..., self.region])
        return drives / TEMPERATURE


def value_features(brain: BrainNetwork, mean_rates: torch.Tensor) -> torch.Tensor:
    """Return what the estimate of future reward reads: every neuron and a constant.

    The two sides are summed, since a mirrored scene is worth the same. The estimate is a
    linear readout, as in the simplest models of reward prediction, and only training uses it.
    Reading the whole brain is an engineering choice, not a finding about spiders.
    """
    both = mean_rates.sum(-2)
    return torch.cat((both, torch.ones_like(both[..., :1])), dim=-1)


def brain_act(brain: BrainNetwork):
    """Return a function from one drive and the brain's state to logits and the next state."""
    readout = CommandReadout(brain)

    def act(drive, state):
        rates, state = brain(*map(hold, drive), state)
        return readout.logits(rates[:, -READ_STEPS:].mean(1)), state

    return act


@torch.inference_mode()
def evaluate(brain: BrainNetwork, arena, decisions: int, act=None) -> dict[str, float]:
    """Always take the best-scoring command, without exploring.

    `act` replaces the brain for baselines that use another network.
    """
    act, state = act or brain_act(brain), None

    def choose(observation):
        nonlocal state
        logits, state = act(as_drive(observation), state)
        return logits.argmax(-1).numpy()

    return measure(arena, decisions, choose)


def measure(arena, decisions: int, choose) -> dict[str, float]:
    """Return the reward per run and how often the last second succeeds."""
    observation, total, success = arena.observe(), 0.0, []
    for _ in range(decisions):
        observation, reward = arena.step(choose(observation))
        total += reward.mean()
        success.append(arena.succeeding)
    return {"reward": total, "success": float(np.mean(np.mean(success[-5:], axis=0) >= arena.steady))}
