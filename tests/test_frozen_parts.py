"""Parts whose design is frozen (see PROJECT_STATUS.md). A failure here means one has changed."""

import math

import numpy as np

from core.connectivity import BASE_SIZE, INPUT_REGIONS, build_connectivity, learning_share
from interfaces.sensory import SensoryEncoder, encode_legs
from training import trace_rl
from training.arena import LostPreyArena, LostPreyPracticeArena


def test_the_compass_is_unchanged():
    wiring = build_connectivity(BASE_SIZE)
    region = wiring.regions["arcuate_body"]
    onto = (wiring.target >= region.start) & (wiring.target < region.stop)
    strength, order = wiring.initial[onto], np.arange(1, onto.sum() + 1)
    found = [onto.sum(), wiring.source[onto] @ order, wiring.sign[onto] @ order,
             np.abs(strength).sum(), strength @ order]
    np.testing.assert_allclose(found, [
        5520, 4389582432, -897372, 539.0474437, 233702.8616], rtol=1e-6)


def test_the_compass_and_the_senses_do_not_learn():
    regions = build_connectivity(BASE_SIZE).regions
    share = learning_share(regions)
    still = {name for name, region in regions.items() if not share[region].any()}
    assert still == {*INPUT_REGIONS, "arcuate_body"}


def test_the_senses_are_unchanged():
    count = 40
    places = np.linspace(0, 1, count)[:, None]
    eyes = SensoryEncoder(64, 32).encode_arrays(
        bearing_rad=(places - 0.5) * math.tau * 0.2, distance_m=0.3 + 1.2 * places,
        speed_m_s=0.2 * places, closing_m_s=0.3 * places[::-1], width_m=0.6 * places,
        in_view=places > 0.2, certainty=0.9 * places, position_confidence=1 - 0.5 * places,
        is_target=np.ones((count, 1), dtype=bool))
    legs = encode_legs(0.1 * places[:, 0], 0.4 - 0.8 * places[:, 0], 8)
    found = [(drive * np.arange(1, drive.size + 1).reshape(drive.shape)).sum()
             for drive in (eyes["motion_input"], eyes["detail_input"], legs)]
    np.testing.assert_allclose(found, [
        561169.9781, 384688.9996, 64413.26076], rtol=1e-6)


def test_the_turning_practice_and_the_learning_rule_are_unchanged():
    assert LostPreyPracticeArena._PACES == (0.65, 1.2)
    assert math.isclose(math.degrees(LostPreyPracticeArena._STOP_WITHIN_RAD), 7)
    assert math.isclose(math.degrees(LostPreyArena._STOP_WITHIN_RAD), 15)
    names = ("_FULL_SHIFT", "_MIN_ALERTNESS", "_SILENT_SLOPE", "_BORED_CURIOSITY",
             "_PERFECT_REWARD", "_FULL_REGION_ERROR", "_USUAL_RATE", "_TRACE_DECISIONS")
    assert [getattr(trace_rl, name) for name in names] == [
        0.15, 0.05, 0.3, 0.3, 1.0, 0.8, 0.3, 24]
