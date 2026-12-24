"""A slow average of a network that is still learning."""

import copy

import torch


class SteadyCopy:
    """Follow a learning network slowly, so single updates that go wrong hardly show.

    The learning network keeps exploring and its results jump up and down. The robot uses this
    copy instead: with a rate of 0.03 it averages roughly the last 30 batches.
    """

    def __init__(self, network: torch.nn.Module, rate: float = 0.03):
        self.learning, self.network, self.rate = network, copy.deepcopy(network), rate

    @torch.no_grad()
    def follow(self) -> None:
        for mine, newest in zip(self.network.parameters(), self.learning.parameters()):
            mine.lerp_(newest, self.rate)
