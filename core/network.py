"""The brain network: fixed regional wiring, leaky neurons and trainable strengths."""

import torch
from torch import nn

from .connectivity import ACTIONS, INPUT_REGIONS, Connectivity, build_connectivity
from .neuron import LeakyRateNeurons
from .synapse import MirroredSynapses


class BrainNetwork(nn.Module):
    """Run both halves together. Tensors keep the sides on their own axis: 0 left, 1 right."""

    def __init__(
        self, wiring: Connectivity | None = None, *, dt: float = 0.02, gain: float = 1.0,
        seed: int = 0,
    ):
        super().__init__()
        wiring = build_connectivity() if wiring is None else wiring
        self.regions = wiring.regions
        self.half_size = wiring.half_size
        self.dt = dt
        self.neurons = LeakyRateNeurons(self.regions, dt=dt)
        self.synapses = MirroredSynapses(wiring, gain=gain, seed=seed)

    def input_size(self, region: str) -> int:
        """Return how many input neurons one side of a sensory region has."""
        if region not in INPUT_REGIONS:
            raise ValueError(f"{region} is not a sensory input region")
        return self.regions[region].stop - self.regions[region].start

    def rest(self, batch: int = 1) -> torch.Tensor:
        return self.neurons.bias.new_zeros(batch, 2, self.half_size)

    def forward(
        self, motion: torch.Tensor, detail: torch.Tensor, legs: torch.Tensor,
        potential: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run sensory drive shaped (batch, time, 2, neurons per side).

        Return rates (batch, time, 2, half size) and the final potential, which
        continues the run when passed back in.
        """
        for name, drive in zip(INPUT_REGIONS, (motion, detail, legs)):
            if drive.ndim != 4 or drive.shape[2:] != (2, self.input_size(name)):
                raise ValueError(f"Expected {name} drive as (batch, time, 2, neurons per side)")
        if not motion.shape[:2] == detail.shape[:2] == legs.shape[:2] or motion.shape[1] == 0:
            raise ValueError("All senses need the same batch and a nonzero duration")
        potential = self.rest(len(motion)) if potential is None else potential
        if potential.shape != (len(motion), 2, self.half_size):
            raise ValueError("Potential does not match this batch and brain size")

        matrix = self.synapses.matrix()
        rates = []
        for step in range(motion.shape[1]):
            external = torch.zeros_like(potential)
            external[..., self.regions["motion_input"]] = motion[:, step]
            external[..., self.regions["detail_input"]] = detail[:, step]
            external[..., self.regions["leg_input"]] = legs[:, step]
            current = self.synapses.current(matrix, self.neurons.rate(potential)) + external
            potential = self.neurons(potential, current)
            rates.append(self.neurons.rate(potential))
        return torch.stack(rates, dim=1), potential

    def action_rates(self, rates: torch.Tensor) -> torch.Tensor:
        """Average each action group, giving (..., 2 sides, actions in ACTIONS order)."""
        selected = rates[..., self.regions["action_selection"]]
        return selected.unflatten(-1, (len(ACTIONS), -1)).mean(-1)
