"""Which neurons may connect, drawn from published C. salei anatomy at region level.

The brain has mirrored halves. Neuron i of the left half pairs with neuron i of the
right half, so one table describes both: a source index below `half_size` is on the
same side as its target, and an index of `half_size` or more is on the opposite side.
"""

from dataclasses import dataclass, replace
import math
import os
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
    "leg_input": 16,
    # Many small cells converge on a few large output neurons. The 4:1 ratio is assumed.
    "mushroom_cells": 112,
    "mushroom_output": 32,
    "arcuate_body": 96,
    "action_selection": 48,
    "descending": 16,
}
INPUT_REGIONS = ("motion_input", "detail_input", "leg_input")
EYE_REGIONS = INPUT_REGIONS[:2]

# Bearings covered by one side of each sensory region. Motion covers half the circle and
# detail covers half the view of the robot's camera.
INPUT_REACH_RAD = {"motion_input": math.pi, "detail_input": math.radians(38)}
INPUT_CHANNELS = 4

# Starting strengths between arcuate columns by the angle between their bearings: a
# narrow excitatory hill on constant inhibition, as in models of the fly heading circuit.
# No measurement of this kind was found for spiders. The hill is too weak to sustain itself:
# it fades within a second after the input ends, so the brain can turn around quickly.
_HOLD = float(os.environ.get("HOLD", 1))  # draft switch: 4 is the old, lasting hill
_COLUMN_EXCITATION = 0.3125 * _HOLD
_COLUMN_WIDTH_RAD = math.radians(28)
_COLUMN_INHIBITION = 0.105 * _HOLD
# Drive into a column when all its inputs are fully active. Strong enough that a new
# target can move the hill within about a second.
_COLUMN_INPUT = 4.0

# Draft COMPASS=turn, or fixed to keep learning out of it (see `learning_share`) (Nam's idea: angle = turning speed x time). The hill of activity lasts, and
# turning moves it around the ring of columns, so it keeps pointing at the place that was seen.
# In every column two of the six neurons on a side answer to a turn to their own side or away
# from it, and pass the hill on to the next column, as in the heading circuit of the fruit fly.
# Nothing like it has been shown in spiders. The numbers were fitted so that the hill follows
# turns of 0.6 to 1.25 times the measured speed; no reward and no lesson was used for that.
_TURNING = dict(
    ee=0.6653, ei=0.2046, ew=0.5675, s=0.4327, sw=1.0414, sh=1.0756, si=0.0383, k=0.5567, kw=0.1379, kj=0.3632, g=1.0509, go=0.6762
)


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    evidence: Evidence
    crosses_midline: bool = False


LINKS = (
    # Sensory tracts from the legs end mostly in the mushroom bodies and partly in the
    # central body (Babu and Barth 1984). Which cells they contact is assumed.
    Link("leg_input", "mushroom_cells", "c_salei"),
    Link("leg_input", "arcuate_body", "c_salei"),
    # Secondary-eye pathway and its large output neurons (Strausfeld and Barth 1993).
    Link("motion_input", "mushroom_cells", "c_salei"),
    Link("mushroom_output", "descending", "c_salei"),
    # The abstracts name both cell types but not the contact between them.
    Link("mushroom_cells", "mushroom_output", "assumed"),
    # A bridge joins the two bodies (Babu and Barth 1984). That it carries output
    # neurons, and that they also contact their own side, is assumed.
    Link("mushroom_output", "mushroom_output", "c_salei", crosses_midline=True),
    # Principal-eye pathway to the columnar central body (Strausfeld et al. 1993).
    Link("detail_input", "arcuate_body", "c_salei"),
    Link("motion_input", "arcuate_body", "assumed"),
    Link("arcuate_body", "arcuate_body", "assumed", crosses_midline=True),
    Link("mushroom_output", "action_selection", "assumed"),
    Link("arcuate_body", "action_selection", "assumed"),
    Link("action_selection", "action_selection", "assumed", crosses_midline=True),
    Link("action_selection", "descending", "assumed"),
)
# Draft SHORT=on: the eyes also speak to the descending neurons directly. A command otherwise
# comes out four brain steps (0.16 s) or more after the eyes saw its reason. The fruit fly has
# such a route for fast escapes; none was found described for spiders.
if os.environ.get("SHORT") == "on":
    LINKS += tuple(Link(name, "descending", "assumed") for name in EYE_REGIONS)
# Draft FEEDBACK=on (Nam's idea): the regions that choose a command also hear which command
# came out, on both sides, so the next step starts from one common decision. Assumed.
if os.environ.get("FEEDBACK") == "on":
    LINKS += tuple(Link("descending", name, "assumed", crosses_midline=True)
                   for name in ("mushroom_output", "action_selection"))


@dataclass(frozen=True)
class Connectivity:
    """Connections onto one half.

    `sign` is +1, -1, or 0 where training may choose. `initial` is the starting strength,
    or NaN where it is drawn at random.
    """

    regions: dict[str, slice]
    target: np.ndarray
    source: np.ndarray
    sign: np.ndarray
    initial: np.ndarray

    @property
    def half_size(self) -> int:
        return max(region.stop for region in self.regions.values())

    @property
    def size(self) -> int:
        return 2 * self.half_size

    def shuffled(
        self, seed: int, *, within_regions: bool = False, only: tuple[str, str] | None = None,
        keep: str | None = None
    ) -> "Connectivity":
        """Draw new sources at random, keeping everything else about each input.

        Sources come from the whole brain, or with `within_regions` from the region and
        sides that fed the neuron before. The second keeps the map of regions but loses
        the wiring inside them, such as the arcuate columns. With `only`, a pair of source and
        target region, that one route is redrawn and every other connection stays. With `keep`,
        all inputs of that region stay, such as those of the inborn compass.
        """
        rng, half = np.random.default_rng(seed), self.half_size
        source = np.empty_like(self.source)
        starts = np.flatnonzero(np.diff(self.target, prepend=-1))
        for start, stop in zip(starts, [*starts[1:], len(self.target)]):
            old, target = self.source[start:stop], self.target[start]
            if within_regions:
                for region in self.regions.values():
                    mine = (old % half >= region.start) & (old % half < region.stop)
                    pool = np.arange(region.start, region.stop)
                    sides = np.unique(old[mine] // half) * half
                    pool = (pool + sides[:, None]).ravel()
                    pool = pool[pool != target]
                    source[start:stop][mine] = rng.choice(pool, mine.sum(), replace=False)
            else:
                choices = rng.choice(self.size - 1, stop - start, replace=False)
                source[start:stop] = choices + (choices >= target)
        if only is not None:
            if not within_regions:
                raise ValueError("One route can only be redrawn within its regions")
            sender, receiver = (self.regions[name] for name in only)
            local = self.source % half
            route = (local >= sender.start) & (local < sender.stop)
            route &= (self.target >= receiver.start) & (self.target < receiver.stop)
            if not route.any():
                raise ValueError(f"No such route: {only}")
            source = np.where(route, source, self.source)
        if keep is not None:
            region = self.regions[keep]
            kept = (self.target >= region.start) & (self.target < region.stop)
            source = np.where(kept, self.source, source)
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
    counts["mushroom_cells"] += size - sum(counts.values())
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
                if name == "arcuate_body" and link.source in EYE_REGIONS:
                    pool = _inputs_to_column(regions, link.source, target)
                if inputs_per_neuron is not None:
                    # Every allowed route gets an equal share, however small its source is.
                    share = min(len(pool), max(1, inputs_per_neuron // len(incoming)))
                    pool = np.sort(rng.choice(pool, share, replace=False))
                pools.append(pool)
            if pools:
                sources.append(np.concatenate(pools))
                targets.append(np.full(len(sources[-1]), target))
    target, source = np.concatenate(targets), np.concatenate(sources)
    sign = _action_signs(regions, target, source, half)
    initial = np.full(len(target), np.nan)
    _wire_columns(regions, target, source, half, sign, initial)
    return Connectivity(regions, target, source, sign, initial)


def input_tuning(region: str, neurons: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the channel and preferred bearing of each input neuron on one side."""
    place = (np.arange(neurons) + 0.5) * INPUT_CHANNELS / neurons
    channel = place.astype(int)
    return channel, (place - channel) * INPUT_REACH_RAD[region]


def arcuate_columns(neurons: int) -> np.ndarray:
    """Return the column of each arcuate neuron on one side, 0 in front and 7 behind.

    Neurons are ordered by layer, then column. The layers share one connection rule
    because no difference in their function was found.
    """
    per_side = ARCUATE_COLUMNS // 2
    return np.arange(neurons) * ARCUATE_LAYERS * per_side // neurons % per_side


def _inputs_to_column(regions, source: str, target: int) -> np.ndarray:
    """Return the input neurons whose preferred bearing lies in the target's column."""
    arcuate, inputs = regions["arcuate_body"], regions[source]
    column = arcuate_columns(arcuate.stop - arcuate.start)[target - arcuate.start]
    _, bearing = input_tuning(source, inputs.stop - inputs.start)
    sector = math.tau / ARCUATE_COLUMNS
    return inputs.start + np.flatnonzero((bearing / sector).astype(int) == column)


def _wire_columns(regions, target, source, half, sign, initial) -> None:
    """Near columns excite each other and far ones inhibit. Inputs excite their column."""
    region = regions["arcuate_body"]
    columns = arcuate_columns(region.stop - region.start)
    sector = math.tau / ARCUATE_COLUMNS
    local = source % half
    onto = (target >= region.start) & (target < region.stop)
    inside = onto & (local >= region.start) & (local < region.stop)
    # Bearings are positive on the left, which is the side of every target here.
    to_bearing = (columns[target[inside] - region.start] + 0.5) * sector
    from_bearing = (columns[local[inside] - region.start] + 0.5) * sector
    from_bearing = np.where(source[inside] < half, from_bearing, -from_bearing)
    apart = np.abs((to_bearing - from_bearing + math.pi) % math.tau - math.pi)
    profile = _COLUMN_EXCITATION * np.exp(-0.5 * (apart / _COLUMN_WIDTH_RAD) ** 2)
    profile -= _COLUMN_INHIBITION
    sources_per_column = np.bincount(target[inside], minlength=half) / ARCUATE_COLUMNS
    initial[inside] = profile / sources_per_column[target[inside]]
    sign[inside] = np.where(apart < 1.5 * sector, 1, -1)

    # Each sensory region is averaged by itself, so silent detail cannot dilute motion.
    for name in EYE_REGIONS:
        inputs = regions[name]
        entering = onto & (source >= inputs.start) & (source < inputs.stop)
        matching = np.bincount(target[entering], minlength=half)
        initial[entering] = _COLUMN_INPUT / matching[target[entering]]
        sign[entering] = 1
    compass = os.environ.get("COMPASS", "")
    if compass in ("turn", "fixed"):
        _wire_turning(regions, target, source, half, sign, initial)
    elif compass:
        raise ValueError(f"unknown COMPASS: {compass}")


def learning_share(regions: dict[str, slice]) -> np.ndarray:
    """Return how much each neuron on one side may change its own inputs and bias.

    With COMPASS=fixed the arcuate body is inborn: learning changes only what reads it. The
    controls with redrawn wiring keep the inputs of the same neurons fixed.
    """
    share = np.ones(max(region.stop for region in regions.values()), dtype=np.float32)
    if os.environ.get("COMPASS") == "fixed":
        share[regions["arcuate_body"]] = 0.0
    if os.environ.get("QUIET") == "on":
        # Draft: senses stay silent without a stimulus. Learning otherwise gives input neurons a
        # bias, and they report prey in the dark.
        for name in INPUT_REGIONS:
            share[regions[name]] = 0.0
    return share


def turning_cells(neurons: int) -> np.ndarray:
    """Return what each arcuate neuron on one side does: 0 holds the direction, 1 answers to a
    turn toward its own side, -1 to a turn away from it."""
    per_place = neurons // (ARCUATE_LAYERS * ARCUATE_COLUMNS // 2)
    number, place = np.arange(neurons) % per_place, np.arange(neurons) // per_place
    kind = np.where(number < per_place // 3, 1, np.where(number < 2 * (per_place // 3), -1, 0))
    return np.where(place < ARCUATE_COLUMNS // 2, 0, kind)


def _wire_turning(regions, target, source, half, sign, initial) -> None:
    region, legs, p = regions["arcuate_body"], regions["leg_input"], _TURNING
    columns, kinds = (f(region.stop - region.start) for f in (arcuate_columns, turning_cells))
    sector, local = math.tau / ARCUATE_COLUMNS, source % half
    onto = (target >= region.start) & (target < region.stop)
    kind = np.zeros(len(target), dtype=int)
    kind[onto] = kinds[target[onto] - region.start]

    inside = onto & (local >= region.start) & (local < region.stop)
    own = source[inside] < half
    place = local[inside] - region.start
    sender, receiver = kinds[place], kind[inside]
    # On the other side a turn toward it is a turn away from here.
    turn = np.where(own, sender, -sender)
    to_bearing = (columns[target[inside] - region.start] + 0.5) * sector
    from_bearing = (columns[place] + 0.5) * sector * np.where(own, 1, -1)
    # A turn to the left moves whatever is seen to the right, so its bearing falls.
    gap = to_bearing - from_bearing + p["sh"] * turn
    gap = np.abs((gap + math.pi) % math.tau - math.pi)
    hill = lambda width: np.exp(-0.5 * (gap / width) ** 2)
    value = np.select(
        [(sender == 0) & (receiver == 0), (sender == 0), (receiver == 0)],
        [p["ee"] * hill(p["ew"]) - p["ei"], p["k"] * hill(p["kw"]) - p["kj"],
         p["s"] * hill(p["sw"]) - p["si"]], 1e-3)
    # Equal senders of one column share its strength; no neuron is wired to itself.
    group = np.stack((target[inside], own, columns[place], sender))
    _, member, alike = np.unique(group, axis=1, return_inverse=True, return_counts=True)
    initial[inside] = value / alike[member.ravel()]
    sign[inside] = np.where(value > 0, 1, -1)

    felt = onto & (local >= legs.start) & (local < legs.stop)
    # Leg neurons: turning toward this side, away from it, walking forward and backward.
    quarter = (legs.stop - legs.start) // 4
    channel = (local[felt] - legs.start) // quarter
    same = channel == np.where(kind[felt] == 1, 0, 1)
    initial[felt] = np.where((kind[felt] == 0) | (channel > 1), 0.0, np.where(
        same, p["g"], -p["go"])) / quarter

    # The eyes speak to the neurons that hold the direction.
    seen = onto & ~inside & ~felt & (kind != 0)
    initial[seen] = 1e-3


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
