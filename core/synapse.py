"""Trainable connection strengths on a fixed wiring pattern."""

import numpy as np
import torch
from torch import nn

from .connectivity import Connectivity


# Below this share of possible connections, sparse storage is the smaller choice.
_SPARSE_BELOW_DENSITY = 0.05


class MirroredSynapses(nn.Module):
    """Apply one set of strengths to both halves, with the sides swapped for the right."""

    def __init__(
        self, wiring: Connectivity, *, gain: float = 1.0, seed: int = 0,
        sparse: bool | None = None,
    ):
        super().__init__()
        self.shape = (wiring.half_size, wiring.size)
        self.sparse = (
            len(wiring.target) < _SPARSE_BELOW_DENSITY * self.shape[0] * self.shape[1]
            if sparse is None else sparse
        )
        # Sparse tensors need their entries ordered by target, then source.
        order = np.lexsort((wiring.source, wiring.target))
        target, source = wiring.target[order], wiring.source[order]
        self.register_buffer("index", torch.from_numpy(np.stack((target, source))).long())
        self.register_buffer("sign", torch.from_numpy(wiring.sign[order]).float())
        inputs = np.bincount(target, minlength=self.shape[0])[target]
        scale = torch.from_numpy(gain / np.sqrt(inputs)).float()
        generator = torch.Generator().manual_seed(seed)
        drawn = torch.randn(len(target), generator=generator) * scale
        initial = torch.from_numpy(wiring.initial[order]).float()
        self.strength = nn.Parameter(torch.where(initial.isnan(), drawn, initial))

    @property
    def weight(self) -> torch.Tensor:
        """Return strengths with the fixed signs enforced, in `index` order."""
        return torch.where(self.sign == 0, self.strength, self.sign * self.strength.abs())

    def matrix(self) -> torch.Tensor:
        """Build the matrix once, then reuse it for every time step of a run."""
        if self.sparse:
            return torch.sparse_coo_tensor(
                self.index, self.weight, self.shape, is_coalesced=True, check_invariants=False
            )
        return self.weight.new_zeros(self.shape).index_put(tuple(self.index), self.weight)

    @staticmethod
    def current(matrix: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        """Map rates (batch, 2 sides, half) to input currents of the same shape."""
        seen = torch.cat((rate, rate.flip(1)), dim=-1)
        flat = seen.reshape(-1, seen.shape[-1])
        out = torch.sparse.mm(matrix, flat.T).T if matrix.is_sparse else flat @ matrix.T
        return out.reshape(rate.shape)
