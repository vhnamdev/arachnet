"""Turn the shared vision memory into drive for the two sensory regions of the brain."""

from dataclasses import dataclass
import math

import numpy as np

from core.connectivity import INPUT_REGIONS
from nervous_system.arcuate_body.spatial_projection import BodyCamera
from nervous_system.optic_neuroplis.motion_detector import CameraView
from nervous_system.optic_neuroplis.shared_memory import SharedVisionMemory


# Every channel is scaled to 0-1 by the value that saturates it. These are hand-set.
FULL_SPEED_M_S = 0.15
FULL_CLOSING_M_S = 0.30
FULL_WIDTH_M = 0.60
FAR_M = 3.0

_VELOCITY_FRAMES = 8
_MIN_VELOCITY_FRAMES = 4
# A surface other than the chosen target is present but does not dominate.
_OTHER_OBJECT_GAIN = 0.5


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


class SensoryEncoder:
    """Spread each measurement over neurons tuned to bearings on their own side.

    Motion neurons cover the whole circle, like the secondary eyes. Detail neurons cover
    only the camera view and only the chosen target, like the principal eyes. Each region
    splits evenly into four channels. This code is an engineering choice, not anatomy.
    """

    MOTION_CHANNELS = ("speed", "closing", "nearness", "width")
    DETAIL_CHANNELS = ("certainty", "doubt", "nearness", "width")

    def __init__(self, motion_neurons: int, detail_neurons: int, *, half_view_rad: float,
                 gain: float = 1.5):
        if min(motion_neurons, detail_neurons) < 4:
            raise ValueError("Each region needs at least one neuron per channel")
        if not 0 < half_view_rad <= math.pi:
            raise ValueError("half_view_rad must be in (0, pi]")
        self.gain = gain
        self._motion = self._layout(motion_neurons, math.pi)
        self._detail = self._layout(detail_neurons, half_view_rad)

    @staticmethod
    def _layout(neurons: int, reach_rad: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Return each neuron's channel and preferred bearing, and the tuning width."""
        place = (np.arange(neurons) + 0.5) * 4 / neurons
        channel = place.astype(int)
        # Tuning stays as wide as in the base brain when more neurons share the range.
        spacing = reach_rad / min(neurons // 4, 16)
        return channel, (place - channel) * reach_rad, spacing

    def encode(self, percepts: list[ObjectPercept]) -> dict[str, np.ndarray]:
        """Return drive for each sensory region, shaped (2 sides, neurons per side)."""
        motion = np.zeros((2, len(self._motion[0])))
        detail = np.zeros((2, len(self._detail[0])))
        for item in percepts:
            nearness = max(0.0, 1.0 - item.distance_m / FAR_M)
            width = 0.0 if item.width_m is None else min(item.width_m / FULL_WIDTH_M, 1.0)
            values = np.array([
                min(item.speed_m_s / FULL_SPEED_M_S, 1.0),
                np.clip(item.closing_m_s / FULL_CLOSING_M_S, 0.0, 1.0),
                nearness, width,
            ]) * item.position_confidence * (1.0 if item.is_target else _OTHER_OBJECT_GAIN)
            # The strongest object wins a neuron, so several objects cannot add up to one.
            np.maximum(motion, self._bumps(self._motion, item.bearing_rad, values), out=motion)
            if item.is_target and item.in_view:
                values = np.array([item.certainty, 1.0 - item.certainty, nearness, width])
                np.maximum(detail, self._bumps(self._detail, item.bearing_rad, values), out=detail)
        return dict(zip(INPUT_REGIONS, (self.gain * motion, self.gain * detail)))

    @staticmethod
    def _bumps(layout, bearing_rad: float, values: np.ndarray) -> np.ndarray:
        channel, preferred, spacing = layout
        # The left side prefers positive bearings and the right side their mirror image.
        difference = np.stack((preferred, -preferred)) - bearing_rad
        difference = (difference + math.pi) % math.tau - math.pi
        return values[channel] * np.exp(-0.5 * (difference / spacing) ** 2)
