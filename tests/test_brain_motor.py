import mujoco
import numpy as np
import pytest

from interfaces.motor import MotorDecoder
from simulation.octopod import OctopodSimulation


def _rates(forward=0.1, backward=0.1, left=0.1, right=0.1, stop=0.1):
    """Ten time steps of 8 neurons per side, two for each group."""
    sides = [np.repeat([forward, backward, turn, stop], 2) for turn in (left, right)]
    return np.tile(sides, (10, 1, 1))


@pytest.mark.parametrize("rates, action", [
    (_rates(forward=0.6), "forward"), (_rates(backward=0.6), "backward"),
    (_rates(left=0.6), "turn_left"), (_rates(right=0.6), "turn_right"),
    (_rates(stop=0.6), "stop"), (np.zeros((2, 8)), "stop"),
    (_rates(forward=0.8, stop=0.5), "forward"),
])
def test_the_most_active_group_wins(rates, action):
    assert MotorDecoder().decode(rates).action == action


def test_mirrored_activity_swaps_only_the_turns():
    rates = np.random.default_rng(0).random((5, 2, 8))
    drives, mirrored = (MotorDecoder().decode(r).drives for r in (rates, rates[:, ::-1]))
    assert np.allclose(mirrored, np.array(drives)[[0, 1, 2, 4, 3]])


@pytest.mark.parametrize("rates", [np.zeros((3, 8)), np.zeros((0, 2, 8)), np.full((2, 8), np.nan), np.zeros((2, 6))])
def test_invalid_rates_are_rejected(rates):
    with pytest.raises(ValueError):
        MotorDecoder().decode(rates)


@pytest.mark.parametrize("asked, measure", [
    ("forward", "ahead"), ("backward", "behind"), ("left", "left"), ("right", "right"),
])
def test_robot_moves_the_way_the_descending_neurons_ask(asked, measure):
    sim = OctopodSimulation()
    for _ in range(round(0.5 / sim.dt)):
        sim.step("stop")
    before = sim.data.qpos[:7].copy()
    action = MotorDecoder().decode(_rates(**{asked: 0.7})).action
    for _ in range(round(2.0 / sim.dt)):
        sim.step(action)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, sim.data.qpos[3:7])
    ahead = sim.data.qpos[0] - before[0]
    yaw = np.arctan2(rotation[3], rotation[0])
    moved = {"ahead": ahead, "behind": -ahead, "left": yaw, "right": -yaw}[measure]
    assert moved > 0.05
