"""Leaky neurons with a continuous firing rate."""

from collections.abc import Mapping
import math

import os

import torch
from torch import nn

LEARN_SPEED = bool(int(os.environ.get('SPEED', 0)))
# Share of its normal speed that the arcuate body keeps while nothing is sensed. 0: no gate.
HOLD = float(os.environ.get('HOLD', 0))


# Time constants are hand-set hyperparameters, not measurements from spiders.
# The mushroom bodies react quickly and the arcuate body holds a direction for longer.
TIME_CONSTANTS_S = {
    "motion_input": 0.02,
    "detail_input": 0.02,
    "mushroom_cells": 0.02,
    "mushroom_output": 0.04,
    "arcuate_body": 0.20,
    "action_selection": 0.10,
    "descending": 0.04,
}


class LeakyRateNeurons(nn.Module):
    """Relax each potential toward its input. The left and right halves share biases."""

    def __init__(
        self, regions: Mapping[str, slice], *, dt: float,
        time_constants_s: Mapping[str, float] = TIME_CONSTANTS_S,
    ):
        super().__init__()
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        step = torch.empty(max(region.stop for region in regions.values()))
        for name, region in regions.items():
            tau = time_constants_s[name]
            if not math.isfinite(tau) or tau <= 0:
                raise ValueError("Time constants must be finite and positive")
            step[region] = -math.expm1(-dt / tau)
        arcuate = torch.zeros(len(step), dtype=torch.bool); arcuate[regions['arcuate_body']] = True
        self.register_buffer('_arcuate', arcuate)
        self.learns_speed = LEARN_SPEED
        if LEARN_SPEED:
            fixed = torch.zeros(len(step), dtype=torch.bool)
            for name in ("motion_input", "detail_input"):
                fixed[regions[name]] = True
            self.register_buffer("_fixed", fixed); self.register_buffer("_start", step)
            self.speed = nn.Parameter(torch.logit(step.clamp(max=0.95)))
        else:
            self.register_buffer("step_fraction", step)
        self.bias = nn.Parameter(torch.zeros_like(step))

    def __getattr__(self, name):
        if name == "step_fraction" and self.__dict__.get("learns_speed"):
            return torch.where(self._fixed, self._start, torch.sigmoid(self.speed))
        return super().__getattr__(name)

    def gate(self, external):
        '''Per copy: 1 while something is sensed, down to HOLD when nothing is.'''
        sensed = external.sum((-2, -1)).clamp(max=1)
        return HOLD + (1 - HOLD) * sensed

    def spread(self, gate):
        '''Give the gate to the arcuate neurons only: (copies, 1, neurons).'''
        return torch.where(self._arcuate, gate[:, None, None], 1.0)

    def forward(self, potential, current, gate=None):
        step = self.step_fraction if gate is None else self.step_fraction * self.spread(gate)
        return potential + step * (current + self.bias - potential)

    @staticmethod
    def rate(potential: torch.Tensor) -> torch.Tensor:
        """Return a rate from 0 (silent) to 1 (saturated)."""
        return torch.tanh(torch.relu(potential))
