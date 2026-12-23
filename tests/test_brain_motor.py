import mujoco
import numpy as np
import pytest

from interfaces.motor import MotorDecoder
from simulation.octopod import OctopodSimulation


def _rates(left, right, back=0.0):
    rates = np.empty((10, 2, 8))
    rates[:, 0, :6], rates[:, 1, :6], rates[:, :, 6:] = left, right, back
    return rates


@pytest.mark.parametrize("rates, action", [
    (_rates(0.6, 0.6), "forward"),
    (_rates(0.6, 0.1), "turn_left"),
    (_rates(0.1, 0.6), "turn_right"),
    (_rates(0.05, 0.05), "stop"),
    (_rates(0.2, 0.2, 0.7), "backward"),
    # Walking wins while its drive is stronger.
    (_rates(0.8, 0.8, 0.5), "forward"),
])
def test_decoded_action(rates, action):
    assert MotorDecoder().decode(rates).action == action


def test_mirrored_activity_reverses_the_turn():
    rates = np.random.default_rng(0).random((5, 2, 8))
    command, mirrored = (MotorDecoder().decode(r) for r in (rates, rates[:, ::-1]))
    assert mirrored.turn == pytest.approx(-command.turn)
    assert mirrored.forward == pytest.approx(command.forward)


@pytest.mark.parametrize("rates", [np.zeros((3, 8)), np.zeros((0, 2, 8)), np.full((2, 8), np.nan)])
def test_invalid_rates_are_rejected(rates):
    with pytest.raises(ValueError):
        MotorDecoder().decode(rates)


@pytest.mark.parametrize("left, right, back, measure", [
    (0.6, 0.6, 0.0, "ahead"), (0.1, 0.1, 0.7, "behind"),
    (0.6, 0.1, 0.0, "left"), (0.1, 0.6, 0.0, "right"),
])
def test_robot_moves_the_way_the_descending_neurons_ask(left, right, back, measure):
    sim = OctopodSimulation()
    for _ in range(round(0.5 / sim.dt)):
        sim.step("stop")
    before = sim.data.qpos[:7].copy()
    action = MotorDecoder().decode(_rates(left, right, back)).action
    for _ in range(round(2.0 / sim.dt)):
        sim.step(action)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, sim.data.qpos[3:7])
    ahead = sim.data.qpos[0] - before[0]
    yaw = np.arctan2(rotation[3], rotation[0])
    moved = {"ahead": ahead, "behind": -ahead, "left": yaw, "right": -yaw}[measure]
    assert moved > 0.05
