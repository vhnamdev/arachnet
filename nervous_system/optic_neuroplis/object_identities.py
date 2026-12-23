"""Persistent IDs for RGB-D surfaces that compete for an attention target."""

from dataclasses import dataclass

import cv2
import numpy as np

from .motion_detector import CameraView


@dataclass
class _Identity:
    point_m: np.ndarray | None
    state: str
    missed_frames: int = 0
    joint_observations: int = 0


class ObjectIdentities:
    """Keep candidate IDs separate from the confirmed attention target."""

    def __init__(self):
        self._next_id = 1
        self._tracks: dict[int, _Identity] = {}
        self.target_id: int | None = None

    def _register(self, point_m: np.ndarray | None) -> int:
        track_id = self._next_id
        self._next_id += 1
        self._tracks[track_id] = _Identity(point_m, "visible")
        return track_id

    def start_target(self, point_m: np.ndarray | None) -> None:
        self.finish_target()
        owner = self._nearest_competitor(point_m)
        self.target_id = self._register(point_m) if owner is None else owner
        self.update_target(point_m, "visible")

    def finish_target(self) -> None:
        if self.target_id is not None:
            self._tracks.pop(self.target_id, None)
        self.target_id = None

    def clear(self) -> None:
        """Clear expired attention tracks while keeping IDs unique within the stream."""
        self._tracks.clear()
        self.target_id = None

    def update_target(self, point_m: np.ndarray | None, state: str) -> None:
        if self.target_id is not None:
            self._tracks[self.target_id] = _Identity(point_m, state)
            if state == "visible" and point_m is not None:
                duplicates = [
                    key for key, track in self._tracks.items()
                    if key != self.target_id and track.joint_observations < 2
                    and track.point_m is not None and np.linalg.norm(track.point_m - point_m) < 0.10
                ]
                for key in duplicates:
                    del self._tracks[key]

    def state(self) -> dict[int, str]:
        return {track_id: track.state for track_id, track in self._tracks.items()}

    def observe(
        self, image: np.ndarray, depth_m: np.ndarray, chroma: np.ndarray,
        view: CameraView | None,
        *,
        target_covered: bool,
    ) -> None:
        if view is None or view.world_position_m is None or self.target_id is None:
            return
        target = self._tracks[self.target_id]
        anchor = target.point_m
        joint_observation = int(target.state == "visible" and not target_covered)
        surfaces = self._surface_points(image, depth_m, chroma, view)
        candidates = [
            point for point in surfaces
            if anchor is None or np.linalg.norm(point - anchor) > 0.085
        ]
        competitors = [(key, track) for key, track in self._tracks.items()
                       if key != self.target_id and track.point_m is not None]
        pairs = sorted(
            (float(np.linalg.norm(point - track.point_m)), key, index)
            for key, track in competitors for index, point in enumerate(candidates)
        )
        matched_tracks: set[int] = set()
        matched_candidates: set[int] = set()
        for distance, key, index in pairs:
            if distance > 0.12:
                break
            if key in matched_tracks or index in matched_candidates:
                continue
            track = self._tracks[key]
            self._tracks[key] = _Identity(
                candidates[index], "visible",
                joint_observations=track.joint_observations + joint_observation,
            )
            matched_tracks.add(key)
            matched_candidates.add(index)

        for key, track in competitors:
            if key not in matched_tracks:
                track.missed_frames += 1
                track.state = "unobserved"
                if track.missed_frames >= 6:
                    del self._tracks[key]
        for index, point in enumerate(candidates):
            if index not in matched_candidates:
                self._register(point)

    def belongs_to_competitor(self, point_m: np.ndarray | None) -> bool:
        owner = self._nearest_competitor(point_m, visible_only=True, max_distance_m=0.09)
        if owner is None or self.target_id is None:
            return False
        anchor = self._tracks[self.target_id].point_m
        return anchor is None or (
            np.linalg.norm(point_m - self._tracks[owner].point_m)
            < np.linalg.norm(point_m - anchor)
        )

    def visible_competitor_id(self, point_m: np.ndarray | None) -> int | None:
        return self._nearest_competitor(point_m, visible_only=True, max_distance_m=0.10)

    def visible_competitor_point(self, track_id: int) -> np.ndarray | None:
        track = self._tracks.get(track_id)
        if track_id == self.target_id or track is None or track.state != "visible":
            return None
        return track.point_m

    def _nearest_competitor(
        self, point_m: np.ndarray | None, *, visible_only: bool = False,
        max_distance_m: float = 0.06,
    ) -> int | None:
        if point_m is None:
            return None
        distances = [
            (float(np.linalg.norm(point_m - track.point_m)), key)
            for key, track in self._tracks.items()
            if key != self.target_id and track.point_m is not None
            and (not visible_only or (track.state == "visible" and track.joint_observations >= 2))
        ]
        distance, key = min(distances, default=(np.inf, None))
        return key if distance < max_distance_m else None

    @staticmethod
    def _surface_points(
        image: np.ndarray, depth_m: np.ndarray, chroma: np.ndarray, view: CameraView
    ) -> list[np.ndarray]:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[..., 1:3].astype(np.float32)
        valid = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < 5.0)
        gradients = np.where(valid, depth_m, 0.0)
        depth_edges = (
            cv2.dilate(gradients, np.ones((3, 3), dtype=np.uint8))
            - cv2.erode(gradients, np.ones((3, 3), dtype=np.uint8)) > 0.055
        )
        mask = valid & ~depth_edges & (np.linalg.norm(lab - chroma, axis=-1) <= 18.0)
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        surfaces: list[np.ndarray] = []
        for label in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 12) + 1:
            ys, xs = np.nonzero(labels == label)
            pixels = np.column_stack((xs, ys))
            x, y = pixels[np.argmin(np.linalg.norm(pixels - centroids[label], axis=1))]
            ray = np.linalg.solve(view.intrinsics, [x, y, 1.0])
            point = view.world_position_m + view.world_from_camera @ (ray * depth_m[y, x])
            # Similar-color regions separated by a stripe can belong to the same surface.
            if not any(np.linalg.norm(point - previous) < 0.105 for previous in surfaces):
                surfaces.append(point)
        return surfaces
