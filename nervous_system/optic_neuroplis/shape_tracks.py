"""Track surfaces by features that a planar LiDAR and a depth camera both measure.

Features are the position, velocity and width of a surface in the LiDAR plane.
Color and texture are left out because LiDAR cannot measure them.
"""

from dataclasses import dataclass, field

import numpy as np


_MAX_WIDTH_M = 0.60
_MIN_POINTS = 2
_MATCH_DISTANCE_M = 0.12
_COVER_DEPTH_M = 0.05
_EMERGE_RANGE_M = 0.16
_EMERGE_ANGLE_RAD = 0.16
_MAX_MISSED_FRAMES = 6
_HISTORY_FRAMES = 6
_MIN_HISTORY_FRAMES = 3


@dataclass(frozen=True)
class SurfaceFeature:
    """One surface in the LiDAR plane, in world coordinates."""

    center_m: np.ndarray
    width_m: float
    # False when a nearer surface cuts off a side, so the width is a lower bound.
    complete: bool
    range_m: float
    bearings_rad: tuple[float, float]
    # A measured point near the middle. The outline midpoint can lie off the surface.
    probe_m: np.ndarray


def scan_points(ranges_m: np.ndarray) -> np.ndarray:
    """Convert a full LiDAR scan to ordered points in the LiDAR plane."""
    angles = np.arange(len(ranges_m)) * (2 * np.pi / len(ranges_m))
    ranges = np.where(np.isfinite(ranges_m), ranges_m, np.nan)
    return np.column_stack((np.cos(angles), np.sin(angles))) * ranges[:, None]


def depth_points(depth_m, intrinsics, body_from_camera, position_body_m, lidar_body_m,
                 *, max_height_error_m: float = 0.012) -> np.ndarray:
    """Slice a depth image at the LiDAR plane, ordered by increasing bearing."""
    height, width = depth_m.shape
    y, x = np.indices((height, width), dtype=float)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(intrinsics).T
    points = (rays * depth_m[..., None]) @ body_from_camera.T + position_body_m - lidar_body_m
    error = np.where(np.isfinite(depth_m) & (depth_m > 0), np.abs(points[..., 2]), np.inf)
    rows = np.argmin(error, axis=0)
    columns = np.arange(width)
    sliced = points[rows, columns, :2].copy()
    sliced[error[rows, columns] > max_height_error_m] = np.nan
    return sliced[::-1]


def surface_features(
    points: np.ndarray, rotation: np.ndarray, origin_m: np.ndarray, *,
    viewpoint: np.ndarray | None = None, wraps: bool = False, range_noise_m: float = 0.0,
) -> list[SurfaceFeature]:
    """Split ordered points at range jumps and describe each narrow surface.

    A side face seen edge-on also counts as a jump, so it cannot bridge two objects.
    `range_noise_m` is the standard deviation from the sensor's specification.
    """
    points = np.asarray(points, dtype=float)
    seen_from = points - (np.zeros(2) if viewpoint is None else viewpoint)
    ranges = np.linalg.norm(seen_from, axis=1)
    valid = np.isfinite(ranges)
    count = len(points)
    if not valid.any():
        return []
    step = np.arctan2(seen_from[:, 1], seen_from[:, 0])
    step = np.abs((np.roll(step, -1) - step + np.pi) % (2 * np.pi) - np.pi)
    near = np.minimum(ranges, np.roll(ranges, -1))
    jump = np.abs(np.roll(ranges, -1) - ranges)
    limit = 0.015 + 1.2 * near * step + 3.0 * range_noise_m
    joined = valid & np.roll(valid, -1) & (jump < limit) & (step < 0.05)
    if not wraps:
        joined[-1] = False
    if joined.all():
        return []
    # Start after a break so that a surface never spans both ends of the array.
    first = int(np.flatnonzero(~joined)[-1]) + 1
    order = (np.arange(count) + first) % count
    breaks = np.flatnonzero(~joined[order]) + 1
    features = []
    for indices in np.split(order, breaks):
        if len(indices) < _MIN_POINTS or not valid[indices].all():
            continue
        ends = points[indices[[0, -1]]]
        width = float(np.linalg.norm(ends[1] - ends[0]))
        if width > _MAX_WIDTH_M:
            continue
        before, after = (indices[0] - 1) % count, (indices[-1] + 1) % count
        at_border = not wraps and (indices[0] == 0 or indices[-1] == count - 1)
        cut = any(
            valid[outer] and ranges[outer] < ranges[inner] - _COVER_DEPTH_M
            for outer, inner in ((before, indices[0]), (after, indices[-1]))
        )
        # The midpoint of the outline does not depend on how densely it is sampled.
        center = ends.mean(axis=0)
        bearings = np.arctan2(ends[:, 1], ends[:, 0])
        features.append(SurfaceFeature(
            rotation @ center + origin_m, width, not (cut or at_border),
            float(np.linalg.norm(center)), (float(bearings[0]), float(bearings[1])),
            rotation @ points[indices[len(indices) // 2]] + origin_m,
        ))
    return features


@dataclass
class Track:
    center_m: np.ndarray
    width_m: float
    state: str = "visible"
    covered_by: int | None = None
    range_m: float = 0.0
    missed_frames: int = 0
    # The nearer surface this one first appeared next to, if any.
    born_beside: int | None = None
    complete: bool = False
    probe_m: np.ndarray | None = None
    history: list = field(default_factory=list)

    @property
    def velocity_m_per_frame(self) -> np.ndarray:
        """Fit a line to recent positions, since one step is close to beam spacing."""
        if len(self.history) < 3:
            return np.zeros(2)
        frames = np.array([frame for frame, _ in self.history], dtype=float)
        centers = np.array([center for _, center in self.history])
        frames -= frames.mean()
        return frames @ (centers - centers.mean(axis=0)) / (frames @ frames)


class ShapeTracks:
    """Keep one ID per surface and hold a covered surface behind what covers it."""

    def __init__(self, *, claim_emerging: bool = True):
        """With `claim_emerging` off, a surface leaving cover always gets a new ID."""
        self.claim_emerging = claim_emerging
        self.tracks: dict[int, Track] = {}
        self._next_id = 1
        self._frame = 0

    def nearest(self, feature: SurfaceFeature) -> int | None:
        """Hand an object over from the camera by comparing shared features."""
        costs = [
            (self._cost(track.center_m, track.width_m, feature), key)
            for key, track in self.tracks.items()
            if track.state != "covered" and track.missed_frames <= 1
        ]
        cost, key = min(costs, default=(np.inf, None))
        return key if cost < _MATCH_DISTANCE_M else None

    @staticmethod
    def _cost(center, width, feature):
        cost = float(np.linalg.norm(center - feature.center_m))
        if feature.complete:
            cost += 0.5 * max(0.0, abs(width - feature.width_m) - 0.03)
        return cost

    def update(self, features: list[SurfaceFeature], rotation, origin_m) -> None:
        self._frame += 1
        predicted = {
            key: track.center_m + track.velocity_m_per_frame * (1 + track.missed_frames)
            for key, track in self.tracks.items() if track.state != "covered"
        }
        free = set(range(len(features)))
        matched = {}
        pairs = sorted(
            (self._cost(center, self.tracks[key].width_m, features[index]), key, index)
            for key, center in predicted.items() for index in free
        )
        for cost, key, index in pairs:
            if cost > _MATCH_DISTANCE_M:
                break
            if key not in matched and index in free:
                matched[key] = index
                free.discard(index)

        # A covered surface can only come back beside the surface that hides it.
        emerging = []
        for key, track in self.tracks.items():
            if not self.claim_emerging or track.state != "covered" or track.covered_by not in matched:
                continue
            cover = features[matched[track.covered_by]]
            for index in free:
                feature = features[index]
                gap = min(abs(_wrap(a - b)) for a in feature.bearings_rad for b in cover.bearings_rad)
                behind = feature.range_m > cover.range_m + _COVER_DEPTH_M
                error = abs(feature.range_m - cover.range_m - track.range_m)
                if behind and gap < _EMERGE_ANGLE_RAD and error < _EMERGE_RANGE_M:
                    emerging.append((gap + error, key, index))
        for _, key, index in sorted(emerging):
            if key not in matched and index in free:
                matched[key] = index
                free.discard(index)
                self.tracks[key].history.clear()

        for key, index in matched.items():
            self._observe(self.tracks[key], features[index])
        for key in [key for key in self.tracks if key not in matched]:
            self._miss(key, predicted.get(key), matched, features, rotation, origin_m)
        for index in free:
            track = Track(features[index].center_m, features[index].width_m)
            self._observe(track, features[index])
            track.born_beside = self._neighbor_in_front(features[index], matched, features)
            self.tracks[self._next_id] = track
            self._next_id += 1

    @staticmethod
    def _neighbor_in_front(feature, matched, features):
        nearby = []
        for key, index in matched.items():
            cover = features[index]
            gap = min(abs(_wrap(a - b)) for a in feature.bearings_rad for b in cover.bearings_rad)
            if gap < _EMERGE_ANGLE_RAD and cover.range_m < feature.range_m - _COVER_DEPTH_M:
                nearby.append((gap, key))
        return min(nearby, default=(None, None))[1]

    def _observe(self, track, feature):
        track.center_m = feature.center_m
        track.complete, track.probe_m = feature.complete, feature.probe_m
        if feature.complete:
            track.width_m = feature.width_m
        track.state, track.covered_by, track.missed_frames = "visible", None, 0
        track.history = [*track.history, (self._frame, feature.center_m)][-_HISTORY_FRAMES:]

    def _miss(self, key, center, matched, features, rotation, origin_m):
        track = self.tracks[key]
        if track.state == "covered":
            if track.covered_by in matched:
                return
            center = track.center_m
        local = rotation.T @ (center - origin_m)
        distance, bearing = float(np.linalg.norm(local)), float(np.arctan2(local[1], local[0]))
        for other, index in matched.items():
            # A surface seen once or twice may be two objects merged by the scan.
            if track.state != "covered" and len(track.history) < _MIN_HISTORY_FRAMES:
                break
            cover = features[index]
            low, high = cover.bearings_rad
            inside = -0.05 <= _wrap(bearing - low) <= _wrap(high - low) + 0.05
            if inside and cover.range_m < distance - _COVER_DEPTH_M:
                track.state, track.covered_by = "covered", other
                track.range_m = distance - cover.range_m
                track.missed_frames = 0
                return
        track.state = "unobserved"
        track.covered_by = None
        track.missed_frames += 1
        if track.missed_frames >= _MAX_MISSED_FRAMES:
            del self.tracks[key]


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi
