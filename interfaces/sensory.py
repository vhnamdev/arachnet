"""Turn the shared vision memory into drive for the two sensory regions of the brain."""

from dataclasses import dataclass
import math
import os

import numpy as np

from core.connectivity import EYE_REGIONS, INPUT_CHANNELS, INPUT_REACH_RAD, input_tuning
from nervous_system.arcuate_body.spatial_projection import BodyCamera
from nervous_system.optic_neuroplis.motion_detector import CameraView
from nervous_system.optic_neuroplis.shared_memory import SharedVisionMemory


# Every channel is scaled to 0-1 by the value that saturates it. These are hand-set.
FULL_SPEED_M_S = 0.15
FULL_CLOSING_M_S = 0.30
FULL_WIDTH_M = 0.60
FULL_WALK_M_S = 0.15
FULL_TURN_RAD_S = math.radians(30)
# Near and far neurons swap over around the distance where stalking begins.
NEAR_M = 0.60
NEAR_EDGE_M = 0.10
# Draft switch: where far neurons start to answer. At NEAR_M they only mirror the near ones; at
# 1 m the eyes tell near, between and far apart.
FAR_M = float(os.environ.get("FAR", NEAR_M))
# Draft switch: with MID=1.0 a third of the distance neurons answer only beyond 1 m. Near and
# far neurons are saturated from 0.9 m on, so without them 0.9 and 1.3 m look the same.
DISTANT_M = float(os.environ.get("MID", 0))

_VELOCITY_FRAMES = 8
_MIN_VELOCITY_FRAMES = 4
# A surface other than the chosen target is present but does not dominate.
_OTHER_OBJECT_GAIN = 0.5
# Index of the distance channel in both regions.
_DISTANCE = 2


@dataclass(frozen=True)
class ObjectPercept:
    """One remembered object seen from the robot. Bearings are positive to the left."""

    bearing_rad: float
    distance_m: float
    # World speed, so the robot's own walking does not count as object motion.
    speed_m_s: float
    # The object's own velocity toward the robot, negative when it leaves.
    closing_m_s: float
    # None until the camera has confirmed enough samples.
    width_m: float | None
    in_view: bool
    # Confidence that this is the remembered object, zero while it is covered or lost.
    certainty: float
    position_confidence: float
    is_target: bool


class VisionPercepts:
    """Read objects from the memory after each vision step and estimate their velocity."""

    def __init__(self, frame_s: float = 0.2):
        if not math.isfinite(frame_s) or frame_s <= 0:
            raise ValueError("frame_s must be finite and positive")
        self.frame_s = frame_s
        self._frame = 0
        self._paths: dict[int, list[tuple[int, np.ndarray]]] = {}

    def read(
        self, memory: SharedVisionMemory, view: CameraView, camera: BodyCamera
    ) -> list[ObjectPercept]:
        self._frame += 1
        body = view.world_from_camera @ camera.body_from_camera.T
        origin = view.world_position_m + body @ (
            memory.lidar_position_body_m - camera.position_body_m)
        half_view = camera_half_view_rad(camera)
        self._paths = {key: path for key, path in self._paths.items() if key in memory.objects}
        percepts = []
        for key, item in memory.objects.items():
            visible = item.state == "visible"
            if visible:
                path = [*self._paths.get(key, []), (self._frame, item.position_m.copy())]
                self._paths[key] = [entry for entry in path
                                    if self._frame - entry[0] < _VELOCITY_FRAMES]
            offset = item.position_m - origin[:2]
            local = np.linalg.solve(body[:2, :2], offset)
            distance, bearing = float(np.linalg.norm(offset)), math.atan2(local[1], local[0])
            velocity = self._velocity(key)
            is_target = key == memory.target_id
            in_view = visible and (
                memory.look_bearing_deg is None if is_target else abs(bearing) <= half_view)
            percepts.append(ObjectPercept(
                bearing_rad=bearing,
                distance_m=distance,
                speed_m_s=float(np.linalg.norm(velocity)),
                closing_m_s=float(-velocity @ offset / max(distance, 1e-6)),
                width_m=item.width_m,
                in_view=in_view,
                certainty=item.identity_confidence if in_view and item.confirmed else 0.0,
                position_confidence=item.position_confidence,
                is_target=is_target,
            ))
        return percepts

    def _velocity(self, key: int) -> np.ndarray:
        """Fit a line to recent world positions, in meters per second."""
        path = self._paths.get(key, [])
        if len(path) < _MIN_VELOCITY_FRAMES:
            return np.zeros(2)
        frames = np.array([frame for frame, _ in path], dtype=float)
        frames -= frames.mean()
        positions = np.array([position for _, position in path])
        return frames @ positions / (frames @ frames) / self.frame_s


def camera_half_view_rad(camera: BodyCamera) -> float:
    """Return half the horizontal field of view, assuming a centered image."""
    return math.atan2(camera.intrinsics[0, 2] + 0.5, camera.intrinsics[0, 0])


def encode_legs(
    walked_m_s: np.ndarray, turned_rad_s: np.ndarray, neurons: int, *, gain: float = 1.5
) -> np.ndarray:
    """Encode the body's own motion as the legs feel it, giving (..., 2 sides, neurons).

    Each side splits evenly into turning toward it, turning away, walking forward and walking
    backward. The brain is told only how fast it moves now, never how far it has turned.
    """
    toward = np.stack((turned_rad_s, -turned_rad_s), -1) / FULL_TURN_RAD_S
    ahead = np.stack((walked_m_s, walked_m_s), -1) / FULL_WALK_M_S
    channels = np.clip(np.stack((toward, -toward, ahead, -ahead), -1), 0.0, 1.0)
    return gain * np.repeat(channels, neurons // channels.shape[-1], axis=-1)


class SensoryEncoder:
    """Spread each measurement over neurons tuned to bearings on their own side.

    Motion neurons cover the whole circle, like the secondary eyes. Detail neurons cover
    only the camera view and only the chosen target, like the principal eyes. Each region
    splits evenly into four channels, and the distance channel alternates between neurons
    that answer to near objects and neurons that answer to far ones. This code is an
    engineering choice, not anatomy.
    """

    MOTION_CHANNELS = ("speed", "closing", "distance", "width")
    DETAIL_CHANNELS = ("certainty", "doubt", "distance", "width")

    def __init__(self, motion_neurons: int, detail_neurons: int, leg_neurons: int = 8, *, gain: float = 1.5):
        if min(motion_neurons, detail_neurons) < INPUT_CHANNELS:
            raise ValueError("Each region needs at least one neuron per channel")
        self.gain = gain
        self.leg_neurons = leg_neurons
        self._motion = self._layout("motion_input", motion_neurons)
        self._detail = self._layout("detail_input", detail_neurons)

    @staticmethod
    def _layout(region: str, neurons: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return each neuron's channel, preferred bearing and tuning width."""
        # Tuning stays as wide as in the base brain when more neurons share the range.
        spacing = INPUT_REACH_RAD[region] / min(neurons // INPUT_CHANNELS, 16)
        channel, preferred = input_tuning(region, neurons)
        spacing = np.full(neurons, spacing)
        # Near, far and perhaps distant neurons take turns; the last two read extra channels.
        measured, groups = np.flatnonzero(channel == _DISTANCE), 3 if DISTANT_M else 2
        for extra in range(1, groups):
            channel[measured[extra::groups]] = INPUT_CHANNELS + extra - 1
        # Neurons of one group stand farther apart when there are three, so they tune wider.
        spacing[measured] *= groups / 2
        return channel, preferred, spacing

    def encode(self, percepts: list[ObjectPercept]) -> dict[str, np.ndarray]:
        """Return drive for each sensory region, shaped (2 sides, neurons per side)."""
        if not percepts:
            return {name: np.zeros((2, len(layout[0])))
                    for name, layout in zip(EYE_REGIONS, (self._motion, self._detail))}
        fields = {
            name: np.array([getattr(item, name) for item in percepts], dtype=float)
            for name in ObjectPercept.__dataclass_fields__
        }
        return self.encode_arrays(**fields)

    def encode_arrays(
        self, *, bearing_rad, distance_m, speed_m_s, closing_m_s, width_m, in_view, certainty,
        position_confidence, is_target,
    ) -> dict[str, np.ndarray]:
        """Encode objects on the last axis, giving (..., 2 sides, neurons per side).

        The fields are those of `ObjectPercept`, with NaN for an unknown width.
        """
        near = 1 / (1 + np.exp((np.asarray(distance_m) - NEAR_M) / NEAR_EDGE_M))
        far = 1 / (1 + np.exp((FAR_M - np.asarray(distance_m)) / NEAR_EDGE_M))
        distant = 1 / (1 + np.exp((DISTANT_M - np.asarray(distance_m)) / NEAR_EDGE_M))
        width = np.nan_to_num(np.clip(width_m / FULL_WIDTH_M, 0.0, 1.0))
        attention = np.where(is_target, 1.0, _OTHER_OBJECT_GAIN) * position_confidence
        motion = np.stack((
            np.clip(speed_m_s / FULL_SPEED_M_S, 0.0, 1.0),
            np.clip(closing_m_s / FULL_CLOSING_M_S, 0.0, 1.0), near, width, far, distant,
        ), axis=-1) * attention[..., None]
        watched = np.logical_and(is_target, in_view)
        detail = np.stack((certainty, 1.0 - certainty, near, width, far, distant), axis=-1)
        detail = detail * watched[..., None]
        # The strongest object wins a neuron, so several objects cannot add up to one.
        return {
            name: self.gain * self._bumps(layout, np.asarray(bearing_rad), values).max(axis=-3)
            for name, layout, values in zip(
                EYE_REGIONS, (self._motion, self._detail), (motion, detail))
        }

    @staticmethod
    def _bumps(layout, bearing_rad: np.ndarray, values: np.ndarray) -> np.ndarray:
        """Return (..., objects, 2 sides, neurons per side)."""
        channel, preferred, spacing = layout
        # The left side prefers positive bearings and the right side their mirror image.
        difference = np.stack((preferred, -preferred)) - bearing_rad[..., None, None]
        difference = (difference + math.pi) % math.tau - math.pi
        return values[..., None, channel] * np.exp(-0.5 * (difference / spacing) ** 2)
