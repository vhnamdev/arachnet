"""Which neurons may connect, drawn from published C. salei anatomy at region level.

The brain has mirrored halves. Neuron i of the left half pairs with neuron i of the
right half, so one table describes both: a source index below `half_size` is on the
same side as its target, and an index of `half_size` or more is on the opposite side.
"""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np


ACTIONS = ("look", "approach", "wait", "avoid")
ARCUATE_COLUMNS = 16
ARCUATE_LAYERS = 2
BASE_SIZE = 512

Evidence = Literal["c_salei", "assumed"]

# Whole-brain counts at the base size. No per-region counts were found for spiders,
# so this split is a design choice. Their order is the order of neurons in a half.
_BASE_COUNTS = {
    "motion_input": 128,
    "detail_input": 64,
    "mushroom_body": 160,
    "arcuate_body": 96,
    "action_selection": 48,
    "descending": 16,
}
INPUT_REGIONS = ("motion_input", "detail_input")


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    evidence: Evidence
    crosses_midline: bool = False


LINKS = (
    # Secondary-eye pathway and its large output neurons (Strausfeld and Barth 1993).
    Link("motion_input", "mushroom_body", "c_salei"),
    Link("mushroom_body", "descending", "c_salei"),
    # The two bodies are joined by a bridge (Babu and Barth 1984). Recurrence within
    # one body is assumed.
    Link("mushroom_body", "mushroom_body", "c_salei", crosses_midline=True),
    # Principal-eye pathway to the columnar central body (Strausfeld et al. 1993).
    Link("detail_input", "arcuate_body", "c_salei"),
    Link("motion_input", "arcuate_body", "assumed"),
    Link("arcuate_body", "arcuate_body", "assumed", crosses_midline=True),
    Link("mushroom_body", "action_selection", "assumed"),
    Link("arcuate_body", "action_selection", "assumed"),
    Link("action_selection", "action_selection", "assumed", crosses_midline=True),
    Link("action_selection", "descending", "assumed"),
)


@dataclass(frozen=True)
class Connectivity:
    """Connections onto one half. `sign` is +1, -1, or 0 where training may choose."""

    regions: dict[str, slice]
    target: np.ndarray
    source: np.ndarray
    sign: np.ndarray

    @property
    def half_size(self) -> int:
        return max(region.stop for region in self.regions.values())

    @property
    def size(self) -> int:
        return 2 * self.half_size

    def shuffled(self, seed: int) -> "Connectivity":
        """Draw new sources from the whole brain, keeping each neuron's input count and signs."""
        rng = np.random.default_rng(seed)
        source = np.empty_like(self.source)
        starts = np.flatnonzero(np.diff(self.target, prepend=-1))
        for start, stop in zip(starts, [*starts[1:], len(self.target)]):
            choices = rng.choice(self.size - 1, stop - start, replace=False)
            source[start:stop] = choices + (choices >= self.target[start])
        return replace(self, source=source)


def region_counts(size: int) -> dict[str, int]:
    """Scale the base split to `size` neurons, keeping whole columns and action groups."""
    if size < 256 or size % 2:
        raise ValueError("Brain size must be an even number of at least 256")
    units = dict.fromkeys(_BASE_COUNTS, 2)
    units["arcuate_body"] = ARCUATE_COLUMNS * ARCUATE_LAYERS
    units["action_selection"] = 2 * len(ACTIONS)
    counts = {
        name: units[name] * round(count * size / BASE_SIZE / units[name])
        for name, count in _BASE_COUNTS.items()
    }
    # The largest region absorbs the rounding.
    counts["mushroom_body"] += size - sum(counts.values())
    return counts


def build_connectivity(
    size: int = BASE_SIZE, *, inputs_per_neuron: int | None = None, seed: int = 0
) -> Connectivity:
    """Connect allowed regions fully, or sample about `inputs_per_neuron` sources per neuron."""
    if inputs_per_neuron is not None and inputs_per_neuron < 1:
        raise ValueError("inputs_per_neuron must be positive")
    regions, start = {}, 0
    for name, count in region_counts(size).items():
        regions[name] = slice(start, start + count // 2)
        start += count // 2
    half = start
    rng = np.random.default_rng(seed)

    targets, sources = [], []
    for name, region in regions.items():
        incoming = [link for link in LINKS if link.target == name]
        for target in range(region.start, region.stop):
            pools = []
            for link in incoming:
                pool = np.arange(regions[link.source].start, regions[link.source].stop)
                if link.crosses_midline:
                    pool = np.concatenate((pool, pool + half))
                pool = pool[pool != target]
                if inputs_per_neuron is not None:
                    # Every allowed route gets an equal share, however small its source is.
                    share = min(len(pool), max(1, inputs_per_neuron // len(incoming)))
                    pool = np.sort(rng.choice(pool, share, replace=False))
                pools.append(pool)
            if pools:
                sources.append(np.concatenate(pools))
                targets.append(np.full(len(sources[-1]), target))
    target, source = np.concatenate(targets), np.concatenate(sources)
    return Connectivity(regions, target, source, _action_signs(regions, target, source, half))


def _action_signs(regions, target, source, half) -> np.ndarray:
    """Different actions inhibit each other. The same action on one side supports itself."""
    region = regions["action_selection"]
    per_action = (region.stop - region.start) // len(ACTIONS)
    local = source % half
    inside = (
        (target >= region.start) & (target < region.stop)
        & (local >= region.start) & (local < region.stop)
    )
    same_action = (target - region.start) // per_action == (local - region.start) // per_action
    sign = np.zeros(len(target), dtype=np.int8)
    sign[inside & ~same_action] = -1
    # Left and right copies of one action may either cooperate or compete.
    sign[inside & same_action & (source < half)] = 1
    return sign
