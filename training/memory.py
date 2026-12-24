"""Draft: keep what matters and let the rest fade."""

import os

import torch

# KEEP: how strongly important parameters resist change (0 switches it off).
# FADE: share of an unimportant strength that is lost at every change.
KEEP, FADE = float(os.environ.get("KEEP", 0)), float(os.environ.get("FADE", 0))


class Keeper:
    """Measure how much each parameter helped earlier lessons and protect it accordingly.

    The gain of a change is the change times the direction that would have helped, summed over
    a lesson (synaptic intelligence, Zenke et al. 2017). It is known at the connection itself.
    """

    def __init__(self, parameters, fading=()):
        self.parameters = list(parameters)
        self.fading = {id(p) for p in fading}
        self.gain = [torch.zeros_like(p) for p in self.parameters]
        self.importance = [torch.zeros_like(p) for p in self.parameters]
        self.seen = set()

    @torch.no_grad()
    def start(self, lesson) -> None:
        """Before a new lesson, turn what helped in the lessons so far into importance."""
        if lesson not in self.seen and self.seen:
            for gain, importance in zip(self.gain, self.importance):
                helped = gain.clamp(min=0)
                importance += helped / helped.mean().clamp(min=1e-12)
                gain.zero_()
        self.seen.add(lesson)

    @torch.no_grad()
    def before(self) -> None:
        self.old = [p.clone() for p in self.parameters]

    @torch.no_grad()
    def after(self) -> None:
        for p, old, gain, importance in zip(
                self.parameters, self.old, self.gain, self.importance):
            change = (p - old) / (1 + KEEP * importance)
            if p.grad is not None:
                gain -= p.grad * change
            p.copy_(old + change)
            if FADE and len(self.seen) > 1 and id(p) in self.fading:
                p.mul_(1 - FADE / (1 + KEEP * importance))
