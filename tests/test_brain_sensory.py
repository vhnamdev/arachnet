from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from core.action_rules import ActionRules
from core.connectivity import ACTIONS
from core.network import BrainNetwork
from interfaces import sensory
from interfaces.sensory import ObjectPercept, SensoryEncoder, VisionPercepts, encode_legs
from nervous_system.arcuate_body.spatial_projection import BodyCamera
from nervous_system.optic_neuroplis.motion_detector import CameraView
from nervous_system.optic_neuroplis.shared_memory import ObjectRecord, SharedVisionMemory


TARGET = ObjectPercept(
    bearing_rad=0.3, distance_m=1.0, speed_m_s=0.1, closing_m_s=0.1, width_m=0.15,
    in_view=True, certainty=0.9, position_confidence=1.0, is_target=True,
)


def _encoder(motion=64, detail=32):
    return SensoryEncoder(motion, detail)


def test_mirrored_object_gives_mirrored_drive():
    left = _encoder().encode([TARGET])
    right = _encoder().encode([replace(TARGET, bearing_rad=-TARGET.bearing_rad)])
    for name in left:
        np.testing.assert_allclose(left[name], right[name][::-1])
        assert left[name][0].max() > left[name][1].max()


@pytest.mark.parametrize("bearing", [0.0, math.pi])
def test_midline_object_drives_both_sides_equally(bearing):
    drive = _encoder().encode([replace(TARGET, bearing_rad=bearing)])["motion_input"]
    np.testing.assert_allclose(drive[0], drive[1], atol=1e-12)
    assert drive.max() > 0


def test_detail_is_silent_for_a_target_outside_the_view():
    drive = _encoder().encode([replace(TARGET, bearing_rad=2.0, in_view=False, certainty=0.0)])
    assert drive["motion_input"].max() > 0
    assert np.all(drive["detail_input"] == 0)


@pytest.mark.parametrize("region", ["motion_input", "detail_input"])
def test_near_and_far_objects_drive_different_distance_neurons(region):
    near, far = (_encoder().encode([replace(TARGET, distance_m=d)])[region] for d in (0.3, 1.2))
    quarter = near.shape[-1] // 4
    near, far = (drive[:, 2 * quarter:3 * quarter] for drive in (near, far))
    groups = 3 if sensory.DISTANT_M else 2
    assert near[:, ::groups].max() > 10 * near[:, 1::groups].max()
    assert far[:, 1::groups].max() > 10 * far[:, ::groups].max()


@pytest.mark.parametrize("region", ("motion_input", "detail_input"))
def test_distant_neurons_answer_only_beyond_one_meter(monkeypatch, region):
    monkeypatch.setattr(sensory, "DISTANT_M", 1.0)
    answers = []
    for distance in (0.7, 1.3):
        drive = _encoder().encode([replace(TARGET, distance_m=distance)])[region]
        quarter = drive.shape[-1] // 4
        answers.append(drive[:, 2 * quarter:3 * quarter])
    (less, more) = answers
    assert more[:, 2::3].max() > 10 * less[:, 2::3].max()
    # Near and far neurons alone hardly tell these two distances apart.
    np.testing.assert_allclose(more[:, 1::3], less[:, 1::3], rtol=0.4)


def test_no_object_gives_no_drive_and_larger_brains_keep_the_range():
    assert all(np.all(drive == 0) for drive in _encoder().encode([]).values())
    small, large = _encoder().encode([TARGET]), _encoder(6362, 3181).encode([TARGET])
    for name in small:
        assert small[name].max() == pytest.approx(large[name].max(), rel=0.15)


@pytest.mark.parametrize("change, action", [
    ({}, "approach"),
    ({"distance_m": 0.4}, "wait"),
    ({"in_view": False}, "look"),
    ({"certainty": 0.3}, "look"),
    ({"width_m": None}, "look"),
    ({"width_m": 0.5}, "avoid"),
    ({"closing_m_s": 0.4}, "avoid"),
    # A charge from behind is avoided before it is identified.
    ({"closing_m_s": 0.4, "in_view": False, "width_m": None}, "avoid"),
])
def test_action_rules(change, action):
    seen = {"distance_m": 1.0, "closing_m_s": 0.1, "width_m": 0.15, "in_view": True,
            "certainty": 0.9} | change
    assert action in ACTIONS
    assert ActionRules().choose(**seen) == action


def test_percepts_use_the_body_frame_and_ignore_the_robots_own_walking():
    camera = BodyCamera(np.array([[100.0, 0, 79.5], [0, 100, 59.5], [0, 0, 1]]),
                        np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]]), np.zeros(3))
    # The robot faces world +y, so an object further along +y is straight ahead.
    body = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    memory = SharedVisionMemory(np.zeros(3))
    memory.objects = {
        1: ObjectRecord(None, [0.2] * 3, np.array([0.0, 2.0]), None),
        2: ObjectRecord(None, [0.2] * 3, np.array([-1.0, 0.0]), None),
    }
    reader = VisionPercepts(frame_s=0.2)
    for step in range(6):
        memory.objects[1].position_m = np.array([0.0, 2.0 - 0.02 * step])
        view = CameraView(camera.intrinsics, body @ camera.body_from_camera,
                          np.array([0.0, 0.03 * step, 0.0]))
        ahead, still = reader.read(memory, view, camera)
    assert ahead.bearing_rad == pytest.approx(0.0, abs=1e-9)
    assert ahead.in_view and not still.in_view
    assert ahead.closing_m_s == pytest.approx(0.1)
    assert still.bearing_rad == pytest.approx(math.pi / 2, abs=0.2)
    assert still.speed_m_s == pytest.approx(0.0, abs=1e-9)


def test_encoded_drive_runs_through_the_brain():
    net = BrainNetwork()
    encoder = _encoder(net.input_size("motion_input"), net.input_size("detail_input"))
    drive = encoder.encode([TARGET])
    motion, detail = (torch.tensor(drive[name], dtype=torch.float32).expand(1, 10, -1, -1)
                      for name in ("motion_input", "detail_input"))
    legs = torch.zeros(1, 10, 2, net.input_size("leg_input"))
    rates, _ = net(motion, detail, legs)
    assert torch.all(rates.isfinite())
    assert rates[0, -1, 0, net.regions["mushroom_cells"]].max() > 0


def test_legs_report_the_present_motion_on_the_side_it_goes_to():
    # Turning left while walking, then turning right on the spot.
    drive = encode_legs(np.array([0.1, 0.0]), np.array([0.4, -0.4]), 8)
    assert drive.shape == (2, 2, 8)
    left, right = drive[0]
    assert left[:2].min() > 0 and np.all(left[2:4] == 0) and left[4:6].min() > 0
    assert np.all(right[:2] == 0) and right[2:4].min() > 0
    np.testing.assert_array_equal(drive[1][:, :4], drive[0][::-1, :4])
    assert np.all(drive[1][:, 4:] == 0)
