"""One object memory written by the camera and the LiDAR.

The camera supplies appearance and is the only source of identity confidence. The LiDAR
supplies position all around the robot, including where the camera cannot see. A surface
that comes out of cover stays a candidate until the camera has compared it with memory.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..arcuate_body.spatial_projection import BodyCamera
from .attention_memory import AttentionMemory
from .motion_detector import CameraView
from .shape_tracks import ShapeTracks, scan_points, surface_features


_MAX_COLOR_DISTANCE = 18.0
_MAX_TEXTURE_DISTANCE = 0.60
_MAX_WIDTH_DIFFERENCE_M = 0.04
_MIN_WIDTH_SAMPLES = 3
_WIDTH_SAMPLES = 15
_CONFIRM_FRAMES = 2
_REJECT_FRAMES = 3
_FORGET_FRAMES = 40
_START_CONFIDENCE = 0.75
_SAME_PLACE_M = 0.15
_MIN_DEPTH_AGREEMENT_M = 0.05
_MAX_EMERGE_RANGE_ERROR_M = 0.16

_MOTION_FRAMES = 10
_MIN_MOTION_FRAMES = 5
_MIN_SPEED_M = 0.006
_MIN_SPEED_RATIO = 5.0
# Net movement needed before a surface counts as moving. The camera can confirm it sooner.
_MIN_TRAVEL_M = 0.06
_MIN_TRAVEL_SEEN_M = 0.04
_MIN_CHANGED_FRACTION = 0.05
_FULL_SPEED_M = 0.03
_FAR_M = 3.0
_PREY_WIDTH_M = (0.05, 0.30)
_CHOOSE_FRAMES = 2


@dataclass(frozen=True)
class Appearance:
    chroma: np.ndarray
    texture: np.ndarray | None


@dataclass
class ObjectRecord:
    """What is remembered about one object, wherever it is now."""

    appearance: Appearance | None
    # Recent uncut widths. One scan is too noisy to serve as the reference.
    widths_m: list[float]
    position_m: np.ndarray
    track: int | None
    # visible, covered, checking, lost or unsure
    state: str = "visible"
    identity_confidence: float = _START_CONFIDENCE
    position_confidence: float = 1.0
    # False while only the LiDAR supports the link to the current track.
    confirmed: bool = True
    unseen_frames: int = 0
    mismatches: int = 0
    came_from: int | None = None
    linked_frame: int = 0
    # The surface hiding it and the range gap, kept if the LiDAR briefly loses the cover.
    cover: int | None = None
    cover_gap_m: float = 0.0
    # Where it was before a link that the camera has not confirmed.
    fallback_m: np.ndarray | None = None

    @property
    def width_m(self) -> float | None:
        if len(self.widths_m) < _MIN_WIDTH_SAMPLES:
            return None
        return float(np.median(self.widths_m))


@dataclass
class _Votes:
    matches: int = 0
    mismatches: int = 0


@dataclass
class SharedVisionMemory:
    """Follow objects with LiDAR and confirm who they are with the camera."""

    lidar_position_body_m: np.ndarray
    range_noise_m: float = 0.01
    # Choose the target from moving surfaces instead of waiting for `remember`.
    select_moving: bool = False
    objects: dict[int, ObjectRecord] = field(default_factory=dict)
    target_id: int | None = None

    def __post_init__(self):
        self.lidar_position_body_m = np.asarray(self.lidar_position_body_m, dtype=float)
        self._tracks = ShapeTracks(claim_emerging=False)
        self._votes: dict[tuple[int, int], _Votes] = {}
        self._born: dict[int, int] = {}
        self._seen: dict[int, tuple[tuple[int, int], Appearance]] = {}
        self._in_image: set[int] = set()
        self._beam_step = 0.0
        self._next_id = 1
        self._frame = 0
        self._crop_ratio = 0.35
        self._view: CameraView | None = None
        self._origin = np.zeros(2)
        self._rotation = np.eye(2)
        self._paths: dict[int, list[tuple[int, np.ndarray]]] = {}
        self._moving: dict[int, int] = {}

    @property
    def has_target(self) -> bool:
        return self.target_id is not None

    @property
    def confidence(self) -> float | None:
        return None if self.target_id is None else self.objects[self.target_id].identity_confidence

    @property
    def object_states(self) -> dict[int, str]:
        return {key: item.state for key, item in self.objects.items()}

    def snapshot(self) -> dict[int, dict]:
        """Return where each remembered object is and how sure each part is."""
        return {
            key: {
                "position_m": item.position_m.copy(), "state": item.state,
                "position_confidence": item.position_confidence,
                "identity_confidence": item.identity_confidence,
                "confirmed_by_camera": item.confirmed,
            }
            for key, item in self.objects.items()
        }

    @property
    def look_bearing_deg(self) -> float | None:
        """Return the body bearing of a target the camera cannot see, positive to the left."""
        if self.target_id is None or self.objects[self.target_id].track in self._seen:
            return None
        local = np.linalg.solve(
            self._rotation, self.objects[self.target_id].position_m - self._origin)
        return float(np.degrees(np.arctan2(local[1], local[0])))

    def step(self, image, depth_m, lidar_ranges_m, view: CameraView, camera: BodyCamera,
             changed_mask: np.ndarray | None = None):
        """Update every object and return a gaze hint if the camera sees the target."""
        self._frame += 1
        self._view = view
        body = view.world_from_camera @ camera.body_from_camera.T
        origin = view.world_position_m + body @ (self.lidar_position_body_m - camera.position_body_m)
        rotation, self._origin = body[:2, :2], origin[:2]
        self._rotation = rotation
        features = surface_features(
            scan_points(lidar_ranges_m), rotation, origin[:2], wraps=True,
            range_noise_m=self.range_noise_m,
        )
        self._tracks.update(features, rotation, origin[:2])
        tracks = self._tracks.tracks
        self._born = {key: self._born.get(key, self._frame) for key in tracks}
        self._votes = {pair: votes for pair, votes in self._votes.items()
                       if pair[0] in self.objects and pair[1] in tracks}

        self._seen, self._in_image = {}, set()
        self._beam_step = 2 * np.pi / len(lidar_ranges_m)
        for key, track in tracks.items():
            if track.state == "visible":
                local = np.linalg.solve(rotation, track.probe_m - origin[:2])
                point = origin + body @ np.array([*local, 0.0])
                if self._project(depth_m.shape, view, point) is not None:
                    self._in_image.add(key)
                sample = self._look_at(image, depth_m, view, point)
                if sample is not None:
                    self._seen[key] = sample

        for key, item in self.objects.items():
            self._follow(key, item)
        self._check_candidates()
        self._check_rivals()
        self._add_objects()
        self._forget()
        if self.select_moving:
            self._watch_motion(changed_mask)
            self._choose_target()
        return self._gaze(image.shape[:2])

    def remember(self, depth_m, hint) -> None:
        """Make the object under a gaze hint the target. Call after `step`."""
        height, width = depth_m.shape
        x, y = round(hint[0] * (width - 1)), round(hint[1] * (height - 1))
        z = float(depth_m[y, x])
        if self._view is None or not np.isfinite(z) or z <= 0:
            return
        view = self._view
        point = view.world_position_m + view.world_from_camera @ (
            np.linalg.solve(view.intrinsics, [x, y, 1.0]) * z)
        distances = {
            key: float(np.linalg.norm(track.center_m - point[:2]))
            for key, track in self._tracks.tracks.items()
            # One scan can merge two neighbors, so the previous track may fit better.
            if track.state != "covered" and track.missed_frames <= 1
        }
        track = min(distances, key=distances.get, default=None)
        if track is None or distances[track] > 0.12:
            return
        owner = next((key for key, item in self.objects.items() if item.track == track), None)
        self.target_id = self._register(track) if owner is None else owner
        self._crop_ratio = hint[2]

    def _watch_motion(self, changed_mask) -> None:
        """Count consecutive frames in which each surface has clearly moved in the world."""
        tracks = self._tracks.tracks
        self._paths = {key: path for key, path in self._paths.items() if key in tracks}
        self._moving = {key: count for key, count in self._moving.items() if key in tracks}
        for key, track in tracks.items():
            # A cut-off outline shifts its midpoint even when the object is still.
            if track.state != "visible" or not track.complete:
                continue
            path = [*self._paths.get(key, []), (self._frame, track.center_m)][-_MOTION_FRAMES:]
            self._paths[key] = path
            moved = self._is_moving(path, self._changed_nearby(key, changed_mask))
            self._moving[key] = self._moving.get(key, 0) + 1 if moved else 0

    @staticmethod
    def _path_motion(path) -> tuple[float, float, float]:
        """Return speed, its ratio to the fit error, and the distance covered by the fit."""
        frames = np.array([frame for frame, _ in path], dtype=float)
        centers = np.array([center for _, center in path])
        span = frames[-1] - frames[0]
        frames -= frames.mean()
        spread = frames @ frames
        offsets = centers - centers.mean(axis=0)
        velocity = frames @ offsets / spread
        residual = offsets - frames[:, None] * velocity
        error = np.sqrt((residual ** 2).sum() / (2 * len(path) - 4) / spread)
        speed = float(np.linalg.norm(velocity))
        return speed, speed / max(float(error), 1e-9), speed * span

    def _is_moving(self, path, seen_changing: bool) -> bool:
        if len(path) < _MIN_MOTION_FRAMES:
            return False
        speed, ratio, travel = self._path_motion(path)
        needed = _MIN_TRAVEL_SEEN_M if seen_changing else _MIN_TRAVEL_M
        return speed > _MIN_SPEED_M and ratio > _MIN_SPEED_RATIO and travel > needed

    def _changed_nearby(self, track: int, changed_mask) -> bool:
        if changed_mask is None or track not in self._seen:
            return False
        x, y = self._seen[track][0]
        state = self._tracks.tracks[track]
        depth = max(float(np.linalg.norm(state.center_m - self._origin)), 0.1)
        half = max(3, round(0.6 * state.width_m * self._view.intrinsics[0, 0] / depth))
        window = changed_mask[max(0, y - half):y + half + 1, max(0, x - half):x + half + 1]
        return bool(window.mean() > _MIN_CHANGED_FRACTION)

    def _interest(self, key: int) -> float:
        """Score a moving surface by speed, nearness and size with fixed weights."""
        track = self._tracks.tracks[key]
        speed = min(self._path_motion(self._paths[key])[0] / _FULL_SPEED_M, 1.0)
        near = max(0.0, 1.0 - self._range(track) / _FAR_M)
        fits = _PREY_WIDTH_M[0] <= track.width_m <= _PREY_WIDTH_M[1]
        return speed + near + 0.5 * fits

    def _choose_target(self) -> None:
        """Pick a target only when there is none, so attention does not jump around."""
        if self.target_id is not None:
            return
        tracks = self._tracks.tracks
        ready = [key for key, count in self._moving.items()
                 if count >= _CHOOSE_FRAMES and tracks[key].state == "visible"]
        if not ready:
            return
        track = max(ready, key=self._interest)
        owner = next((key for key, item in self.objects.items() if item.track == track), None)
        self.target_id = self._register(track) if owner is None else owner

    def _register(self, track: int) -> int:
        state = self._tracks.tracks[track]
        seen = self._seen.get(track)
        self.objects[self._next_id] = ObjectRecord(
            None if seen is None else seen[1], [state.width_m] if state.complete else [],
            state.center_m, track, linked_frame=self._frame,
        )
        self._next_id += 1
        return self._next_id - 1

    @staticmethod
    def _project(shape, view, point):
        """Return the pixel and depth of a world point, or None outside the image."""
        local = view.world_from_camera.T @ (point - view.world_position_m)
        if local[2] <= 0:
            return None
        projected = view.intrinsics @ local
        x, y = (int(round(value)) for value in projected[:2] / local[2])
        height, width = shape
        if not (3 <= x < width - 3 and 3 <= y < height - 3):
            return None
        return x, y, float(local[2])

    @classmethod
    def _look_at(cls, image, depth_m, view, point):
        """Sample appearance where a LiDAR surface projects into the camera image."""
        pixel = cls._project(depth_m.shape, view, point)
        if pixel is None:
            return None
        x, y, expected = pixel
        z = float(depth_m[y, x])
        if not np.isfinite(z) or abs(z - expected) > _MIN_DEPTH_AGREEMENT_M:
            return None
        rows, columns = slice(max(0, y - 5), y + 6), slice(max(0, x - 5), x + 6)
        surface = np.abs(depth_m[rows, columns] - z) < 0.02 + 0.02 * z
        lab = cv2.cvtColor(image[rows, columns], cv2.COLOR_BGR2LAB)[..., 1:3].astype(np.float32)
        chroma = np.median(lab[surface], axis=0)
        return (x, y), Appearance(chroma, AttentionMemory._texture(image, depth_m, (x, y)))

    def _compare(self, item: ObjectRecord, track: int) -> bool | None:
        """Return whether the camera sees the same object, or None if it cannot tell."""
        seen = self._seen.get(track)
        if seen is None or item.appearance is None:
            return None
        state = self._tracks.tracks[track]
        if not state.complete:
            # A sliver beside a cover mixes in the cover's color and hides the width.
            return None
        known, now = item.appearance, seen[1]
        if np.linalg.norm(known.chroma - now.chroma) > _MAX_COLOR_DISTANCE:
            return False
        if known.texture is not None and now.texture is not None:
            if np.linalg.norm(known.texture - now.texture) > _MAX_TEXTURE_DISTANCE:
                return False
        # Far away, beams are spaced too widely for the fixed limit.
        limit = max(_MAX_WIDTH_DIFFERENCE_M, 2 * self._range(state) * self._beam_step)
        if item.width_m is not None and abs(state.width_m - item.width_m) > limit:
            return False
        return True

    def _follow(self, key: int, item: ObjectRecord) -> None:
        track = self._tracks.tracks.get(item.track)
        if track is None:
            item.track = None
            if item.state != "unsure":
                item.state = "lost"
            item.position_confidence *= 0.9
            item.unseen_frames += 1
            return
        item.position_m = track.center_m
        if track.state == "covered":
            item.cover, item.cover_gap_m = track.covered_by, track.range_m
        if track.state != "visible":
            item.state = "covered" if track.state == "covered" else item.state
            item.position_confidence *= 0.97
            item.unseen_frames += 1
            return
        item.state, item.position_confidence, item.unseen_frames = "visible", 1.0, 0
        same = self._compare(item, item.track)
        if same is None:
            # LiDAR contact keeps the position current and never raises identity confidence.
            item.identity_confidence *= 0.995
            if item.appearance is None and item.track in self._seen:
                item.appearance = self._seen[item.track][1]
        elif same:
            item.identity_confidence = min(1.0, item.identity_confidence + 0.10)
            item.confirmed, item.mismatches, item.fallback_m = True, 0, None
            item.widths_m = [*item.widths_m, track.width_m][-_WIDTH_SAMPLES:]
        else:
            item.identity_confidence *= 0.75
            item.mismatches += 1
            if item.mismatches >= _REJECT_FRAMES:
                self._votes[key, item.track] = _Votes(mismatches=_REJECT_FRAMES)
                item.track, item.state, item.mismatches = None, "lost", 0
                if item.fallback_m is not None:
                    item.position_m, item.fallback_m = item.fallback_m, None

    def _range(self, track) -> float:
        return float(np.linalg.norm(track.center_m - self._origin))

    def _owned(self) -> set[int]:
        return {item.track for item in self.objects.values() if item.track is not None}

    def _candidates(self, item: ObjectRecord) -> list[int]:
        """List unclaimed surfaces that could be this object, judged by position alone."""
        tracks, owned = self._tracks.tracks, self._owned()
        free = [key for key, track in tracks.items() if track.state == "visible" and key not in owned]
        if item.state == "covered":
            cover = tracks.get(item.cover)
            if cover is None:
                return []
            expected = self._range(cover) + item.cover_gap_m
            return [key for key in free if tracks[key].born_beside == item.cover
                    and abs(self._range(tracks[key]) - expected) < _MAX_EMERGE_RANGE_ERROR_M]
        if item.state in ("lost", "checking") and item.track is None:
            reach = min(0.60, 0.15 + 0.04 * item.unseen_frames)
            return [key for key in free
                    if np.linalg.norm(tracks[key].center_m - item.position_m) < reach]
        return []

    def _check_candidates(self) -> None:
        claims: dict[int, list[int]] = {}
        provisional = []
        for key, item in self.objects.items():
            matching, waiting, undecided = [], [], 0
            for track in self._candidates(item):
                votes = self._votes.setdefault((key, track), _Votes())
                same = self._compare(item, track)
                votes.matches += same is True
                votes.mismatches += same is False
                if votes.mismatches >= _CONFIRM_FRAMES:
                    continue
                if votes.matches - votes.mismatches >= _CONFIRM_FRAMES:
                    matching.append(track)
                elif track not in self._in_image:
                    waiting.append(track)
                else:
                    undecided += 1
            if len(matching) > 1:
                self._doubt(item)
            elif matching:
                claims.setdefault(matching[0], []).append(key)
            elif len(waiting) == 1 and not undecided and self._frame - self._born[waiting[0]] >= _CONFIRM_FRAMES:
                provisional.append((key, waiting[0]))
        for track, keys in claims.items():
            if len(keys) > 1:
                for key in keys:
                    self._doubt(self.objects[key])
            else:
                self._link(self.objects[keys[0]], track, confirmed=True)
        for key, track in provisional:
            if track not in self._owned():
                self._link(self.objects[key], track, confirmed=False)

    def _link(self, item: ObjectRecord, track: int, *, confirmed: bool) -> None:
        old = self._tracks.tracks.get(item.track)
        item.came_from = item.cover if item.state == "covered" else None
        if not confirmed and item.fallback_m is None:
            item.fallback_m = item.position_m
        if old is not None and old.state == "covered":
            del self._tracks.tracks[item.track]
        item.track, item.state, item.confirmed = track, "visible", confirmed
        item.position_m = self._tracks.tracks[track].center_m
        item.linked_frame, item.unseen_frames, item.position_confidence = self._frame, 0, 1.0
        if not confirmed:
            item.identity_confidence = min(item.identity_confidence, 0.5)

    @staticmethod
    def _doubt(item: ObjectRecord) -> None:
        item.track, item.state, item.confirmed = None, "unsure", False
        item.identity_confidence = min(item.identity_confidence, 0.3)

    def _check_rivals(self) -> None:
        """Withdraw a link when a second matching object leaves the same cover."""
        tracks, owned = self._tracks.tracks, self._owned()
        for key, item in self.objects.items():
            if item.came_from is None or item.track is None:
                continue
            linked = tracks[item.track]
            if linked.state != "visible":
                continue
            for track, state in tracks.items():
                late = self._born[track] > self._born.get(item.track, 0)
                if track in owned or not late or state.born_beside != item.came_from:
                    continue
                if np.linalg.norm(state.center_m - linked.center_m) < _SAME_PLACE_M:
                    # Two objects cannot overlap, so the scan has split one surface.
                    continue
                votes = self._votes.setdefault((key, track), _Votes())
                same = self._compare(item, track)
                votes.matches += same is True
                votes.mismatches += same is False
                if votes.matches >= _CONFIRM_FRAMES > votes.mismatches:
                    self._doubt(item)
                    break

    def _add_objects(self) -> None:
        """Remember other objects the camera has seen, so they are not mistaken for lost ones."""
        owned = self._owned()
        undecided = {
            track for item in self.objects.values() for track in self._candidates(item)
        }
        pending = {
            track for (key, track), votes in self._votes.items()
            if self.objects[key].came_from is not None and votes.matches and not votes.mismatches
        }
        missing = [
            (item.position_m, _SAME_PLACE_M + 0.04 * self._tracks.tracks[item.track].missed_frames)
            for item in self.objects.values()
            if item.track in self._tracks.tracks
            and self._tracks.tracks[item.track].state == "unobserved"
        ]
        for key, track in self._tracks.tracks.items():
            rejected = [votes.mismatches >= _CONFIRM_FRAMES
                        for (_, other), votes in self._votes.items() if other == key]
            held = key in undecided and not (rejected and all(rejected))
            # A surface at the spot where another was just lost may be the same object.
            held = held or any(
                np.linalg.norm(track.center_m - spot) < reach for spot, reach in missing)
            if (track.state == "visible" and track.complete and key in self._seen
                    and key not in owned and not held and key not in pending
                    and self._frame - self._born[key] >= _CONFIRM_FRAMES):
                self._register(key)

    def _forget(self) -> None:
        for key in [key for key, item in self.objects.items()
                    if item.track is None and (
                        item.unseen_frames >= _FORGET_FRAMES
                        # Neighbors merged by one scan leave objects that never settle.
                        or key != self.target_id and len(item.widths_m) < _MIN_WIDTH_SAMPLES)]:
            del self.objects[key]
            if key == self.target_id:
                self.target_id = None

    def _gaze(self, image_shape) -> tuple[float, float, float] | None:
        if self.target_id is None:
            return None
        item = self.objects[self.target_id]
        if item.track not in self._seen or not item.confirmed:
            return None
        (x, y), _ = self._seen[item.track]
        height, width = image_shape
        return x / (width - 1), y / (height - 1), self._crop_ratio
