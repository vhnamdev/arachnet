"""Keep one visually confirmed target through brief interruptions."""

from dataclasses import dataclass

import cv2
import numpy as np

from .motion_detector import CameraView
from .object_identities import ObjectIdentities


_START_CONFIDENCE = 0.75
_FORGET_CONFIDENCE = 0.22
_REFERENCE_MATCH_QUALITY = 0.88
_AMBIGUITY_MARGIN = 0.12
_TEXTURE_RADIUS_PX = 8
_MIN_TEXTURE_PIXELS = 30
_MIN_TEXTURE_CONTRAST = 9.0
_MAX_TEXTURE_DISTANCE = 0.85
_REACQUISITION_TEXTURE_DISTANCE = 0.45
_EXTRA_TEXTURE_MISSES = 3
_EXTRA_OCCLUSION_MISSES = 8
_OCCLUSION_GRACE_FRAMES = 2


@dataclass
class _Target:
    chroma: np.ndarray
    center_xy: np.ndarray
    depth_m: float
    world_point_m: np.ndarray | None
    crop_ratio: float
    confidence: float = _START_CONFIDENCE
    world_velocity_m_per_frame: np.ndarray | None = None
    texture: np.ndarray | None = None


@dataclass(frozen=True)
class _Match:
    pixel: tuple[int, int]
    quality: float
    ambiguous: bool
    world_point_m: np.ndarray | None


class AttentionMemory:
    """Reacquire a target using color, surface texture, depth and recent motion."""

    def __init__(
        self, *, max_missed_frames: int = 6, use_motion_prior: bool = True,
        use_texture: bool = True, use_texture_reacquisition: bool = True,
        use_object_ids: bool = True, keep_occluded_id: bool = True,
    ):
        if max_missed_frames < 1:
            raise ValueError("max_missed_frames must be positive")
        self.max_missed_frames = max_missed_frames
        self.use_motion_prior = use_motion_prior
        self.use_texture = use_texture
        self.use_texture_reacquisition = use_texture_reacquisition
        self.keep_occluded_id = keep_occluded_id
        self._identities = ObjectIdentities() if use_object_ids else None
        self._target: _Target | None = None
        self._missed_frames = 0
        self._last_occluded_miss: int | None = None
        self._occluder_id: int | None = None

    @property
    def has_target(self) -> bool:
        return self._target is not None

    @property
    def confidence(self) -> float | None:
        """Return the current track score, or None if the track was forgotten."""
        return None if self._target is None else self._target.confidence

    @property
    def target_id(self) -> int | None:
        return None if self._identities is None else self._identities.target_id

    @property
    def object_states(self) -> dict[int, str]:
        return {} if self._identities is None else self._identities.state()

    def remember(
        self,
        image: np.ndarray,
        depth_m: np.ndarray,
        view: CameraView | None,
        hint: tuple[float, float, float],
    ) -> None:
        """Start a track from the center of a motion cue and its RGB-D patch."""
        height, width = depth_m.shape
        cx, cy, crop_ratio = hint
        x, y = round(cx * (width - 1)), round(cy * (height - 1))
        z = float(depth_m[y, x])
        if not np.isfinite(z) or z <= 0:
            return

        patch = image[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        chroma = np.median(lab[..., 1:3], axis=(0, 1)).astype(np.float32)
        center = np.array([x, y], dtype=float)
        texture = self._texture(image, depth_m, (x, y)) if self.use_texture else None
        self._target = _Target(
            chroma, center, z, self._world_point(center, z, view), crop_ratio, texture=texture
        )
        self._missed_frames = 0
        self._last_occluded_miss = None
        self._occluder_id = None
        if self._identities is not None:
            self._identities.start_target(self._target.world_point_m)

    def locate(
        self, image: np.ndarray, depth_m: np.ndarray, view: CameraView | None
    ) -> tuple[float, float, float] | None:
        """Return a fovea hint only when matching pixels are observed now."""
        target = self._target
        if target is None:
            return None

        center, expected_z = self._expected_location(target, view)
        foreground = None
        if self._identities is not None:
            foreground = self._foreground_depth(depth_m, center, expected_z)
            self._identities.observe(
                image, depth_m, target.chroma, view, target_covered=foreground is not None
            )
            if self.keep_occluded_id:
                foreground = self._follow_occluder(depth_m, center, expected_z, view, foreground)
        match = self._match(image, depth_m, target, center, expected_z, view, foreground=foreground)
        can_reacquire = (
            self.use_texture_reacquisition and target.texture is not None
            and target.world_point_m is not None and view is not None
            and view.world_position_m is not None
        )
        if match is None and can_reacquire:
            match = self._match(
                image, depth_m, target, center, expected_z, view, reacquire=True, foreground=foreground
            )
        if match is None or match.ambiguous:
            self._missed_frames += 1
            covered = foreground is not None and self.keep_occluded_id
            if covered:
                self._last_occluded_miss = self._missed_frames
                target.confidence -= 0.02
            elif match is not None:
                target.confidence -= 0.17
            else:
                target.confidence -= 0.045 if can_reacquire else 0.08
            expiry = self.max_missed_frames + (_EXTRA_TEXTURE_MISSES if can_reacquire else 0)
            if (
                self._last_occluded_miss is not None
                and self._missed_frames - self._last_occluded_miss <= _OCCLUSION_GRACE_FRAMES
            ):
                expiry += _EXTRA_OCCLUSION_MISSES
            if (
                target.confidence < _FORGET_CONFIDENCE
                or self._missed_frames >= expiry
            ):
                self._forget_target()
            elif self._identities is not None:
                state = "occluded" if foreground is not None else "unobserved"
                self._identities.update_target(target.world_point_m, state)
            return None

        # A plausible match can still weaken the track. Its quality is compared
        # with a reference, rather than rewarding every in-gate observation.
        if match.quality >= _REFERENCE_MATCH_QUALITY:
            confidence_change = 0.12 * match.quality
        else:
            confidence_change = 0.10 * (match.quality - _REFERENCE_MATCH_QUALITY)
        target.confidence = min(1.0, target.confidence + confidence_change)
        if target.confidence < _FORGET_CONFIDENCE:
            self._forget_target()
            return None

        x, y = match.pixel
        if match.world_point_m is not None and target.world_point_m is not None:
            measured = (match.world_point_m - target.world_point_m) / (1 + self._missed_frames)
            previous = target.world_velocity_m_per_frame
            target.world_velocity_m_per_frame = (
                measured if previous is None else 0.5 * previous + 0.5 * measured
            )
        else:
            target.world_velocity_m_per_frame = None
        target.center_xy = np.array([x, y], dtype=float)
        target.depth_m = float(depth_m[y, x])
        target.world_point_m = match.world_point_m
        if self._identities is not None:
            self._identities.update_target(target.world_point_m, "visible")
        self._missed_frames = 0
        self._last_occluded_miss = None
        self._occluder_id = None
        height, width = depth_m.shape
        return x / max(width - 1, 1), y / max(height - 1, 1), target.crop_ratio

    def _forget_target(self) -> None:
        self._target = None
        self._occluder_id = None
        if self._identities is not None:
            self._identities.clear()

    def _follow_occluder(
        self,
        depth_m: np.ndarray,
        center: np.ndarray,
        expected_z: float,
        view: CameraView | None,
        foreground: float | None,
    ) -> float | None:
        identities = self._identities
        if identities is None or view is None or view.world_position_m is None:
            return foreground
        if foreground is not None:
            point = self._world_point(center, foreground, view)
            occluder_id = identities.visible_competitor_id(point)
            if occluder_id is not None:
                self._occluder_id = occluder_id
            return foreground

        if self._occluder_id is None:
            return None
        point = identities.visible_competitor_point(self._occluder_id)
        if point is None:
            return None
        # The frozen target center can drift outside the foreground as both objects
        # move. Renew support only near that center and from the same observed ID.
        camera_point = view.world_from_camera.T @ (point - view.world_position_m)
        if not 0 < camera_point[2] < expected_z - 0.055:
            return None
        pixel = (view.intrinsics @ camera_point)[:2] / camera_point[2]
        if np.linalg.norm(pixel - center) > 0.18 * max(depth_m.shape):
            return None
        return self._foreground_depth(depth_m, pixel, expected_z)

    @staticmethod
    def _foreground_depth(depth_m: np.ndarray, center: np.ndarray, expected_z: float) -> float | None:
        x, y = round(center[0]), round(center[1])
        height, width = depth_m.shape
        if expected_z <= 0 or not (0 <= x < width and 0 <= y < height):
            return None
        patch = depth_m[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        foreground = np.isfinite(patch) & (patch > 0) & (patch < expected_z - 0.055)
        if np.count_nonzero(foreground) <= 0.6 * patch.size:
            return None
        return float(np.median(patch[foreground]))

    @staticmethod
    def _world_point(
        center: np.ndarray, depth_m: float, view: CameraView | None
    ) -> np.ndarray | None:
        if view is None or view.world_position_m is None:
            return None
        ray = np.linalg.solve(view.intrinsics, np.array([*center, 1.0]))
        return view.world_position_m + view.world_from_camera @ (ray * depth_m)

    @staticmethod
    def _expected_location(
        target: _Target, view: CameraView | None
    ) -> tuple[np.ndarray, float]:
        if target.world_point_m is None or view is None or view.world_position_m is None:
            return target.center_xy, target.depth_m

        point = view.world_from_camera.T @ (target.world_point_m - view.world_position_m)
        if point[2] <= 0:
            return target.center_xy, 0.0
        projected = view.intrinsics @ point
        return projected[:2] / point[2], float(point[2])

    def _match(
        self, image: np.ndarray, depth_m: np.ndarray, target: _Target,
        center: np.ndarray, expected_z: float, view: CameraView | None,
        *, reacquire: bool = False, foreground: float | None = None,
    ) -> _Match | None:
        if expected_z <= 0:
            return None

        height, width = depth_m.shape
        radius = max(width, height) * (0.18 + 0.03 * self._missed_frames)
        if reacquire:
            radius = max(radius, 0.60 * max(width, height))
        x0, y0 = max(0, int(center[0] - radius)), max(0, int(center[1] - radius))
        x1, y1 = min(width, int(center[0] + radius) + 1), min(height, int(center[1] + radius) + 1)
        if x0 >= x1 or y0 >= y1:
            return None

        crop = image[y0:y1, x0:x1]
        chroma = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[..., 1:3].astype(np.float32)
        crop_depth = depth_m[y0:y1, x0:x1]
        depth_tolerance = max(0.12, 0.20 * expected_z)
        if reacquire:
            depth_tolerance = max(depth_tolerance, 0.18, 0.28 * expected_z)
        color_error = np.linalg.norm(chroma - target.chroma, axis=-1) / 18.0
        depth_error = np.abs(crop_depth - expected_z) / depth_tolerance
        matches = (
            (color_error <= 1.0)
            & np.isfinite(crop_depth) & (crop_depth > 0)
            & (depth_error <= 1.0)
        )
        if foreground is not None:
            matches &= crop_depth > foreground + 0.035
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(matches.astype(np.uint8))
        candidates = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 12) + 1
        if candidates.size == 0:
            return None

        center_in_crop = center - np.array([x0, y0])
        position_error = np.linalg.norm(centroids[candidates] - center_in_crop, axis=1) / radius
        retained = []
        for candidate, offset in zip(candidates, position_error):
            component = labels == candidate
            ys, xs = np.nonzero(component)
            pixels = np.column_stack((xs, ys))
            centroid = centroids[candidate]
            closest = pixels[np.argmin(np.linalg.norm(pixels - centroid, axis=1))]
            pixel = int(closest[0] + x0), int(closest[1] + y0)
            world_point = self._world_point(np.array(pixel), float(depth_m[pixel[1], pixel[0]]), view)
            if reacquire:
                evidence = self._verify_texture(image, depth_m, target, view, pixels, x0, y0)
                if evidence is None:
                    continue
                pixel, world_point, texture_error = evidence
            elif not self._consistent_motion(target, world_point):
                continue
            elif target.texture is not None:
                texture = self._texture(image, depth_m, pixel)
                if (
                    texture is not None
                    and np.linalg.norm(texture - target.texture) > _MAX_TEXTURE_DISTANCE
                ):
                    continue
            if self._identities is not None and self._identities.belongs_to_competitor(world_point):
                continue

            penalty = (
                0.35 * float(np.median(color_error[component]))
                + 0.20 * float(np.median(depth_error[component]))
                + 0.45 * min(float(offset), 1.0)
            )
            if reacquire:
                # A strong surface match offsets uncertainty about its old image position.
                penalty = 0.25 * texture_error + 0.50 * penalty
            retained.append((offset, centroid, pixel, world_point, 1.0 - penalty))
        if not retained:
            return None

        _, centroid, pixel, world_point, quality = min(retained, key=lambda entry: entry[0])
        ambiguous = any(
            other_quality >= quality - _AMBIGUITY_MARGIN
            and np.linalg.norm(other_center - centroid) > min(12.0, 0.25 * radius)
            for _, other_center, _, _, other_quality in retained
        )
        return _Match(pixel, quality, ambiguous, world_point)

    def _verify_texture(
        self, image: np.ndarray, depth_m: np.ndarray, target: _Target, view: CameraView | None,
        component_xy: np.ndarray, x0: int, y0: int,
    ) -> tuple[tuple[int, int], np.ndarray, float] | None:
        if target.texture is None or target.world_point_m is None:
            return None

        # Check the center and nearby surface patches when an occluder cuts the component.
        center = component_xy.mean(axis=0)
        offsets = np.array([[0, 0], [-6, 0], [6, 0], [0, -6], [0, 6]])
        sample_indices = np.unique(np.argmin(
            np.linalg.norm(component_xy[None, :, :] - (center + offsets)[:, None, :], axis=2), axis=1
        ))
        best = None
        for dx, dy in component_xy[sample_indices]:
            pixel = int(dx + x0), int(dy + y0)
            texture = self._texture(image, depth_m, pixel)
            if texture is None:
                continue
            error = float(np.linalg.norm(texture - target.texture))
            if error > _REACQUISITION_TEXTURE_DISTANCE:
                continue
            point = self._world_point(np.array(pixel), float(depth_m[pixel[1], pixel[0]]), view)
            if point is None or not self._within_reacquisition_region(target, point):
                continue
            if best is None or error < best[2]:
                best = pixel, point, error
        return best

    def _within_reacquisition_region(self, target: _Target, point: np.ndarray) -> bool:
        displacement = point - target.world_point_m
        velocity = target.world_velocity_m_per_frame
        speed = 0.0 if velocity is None else float(np.linalg.norm(velocity))
        if np.linalg.norm(displacement) > min(0.45, 0.12 + 0.09 * self._missed_frames):
            return False
        if self.use_motion_prior and speed >= 0.012:
            direction = velocity / speed
            across = np.linalg.norm(displacement - (displacement @ direction) * direction)
            return across <= 0.06
        return True

    @staticmethod
    def _texture(
        image: np.ndarray, depth_m: np.ndarray, pixel: tuple[int, int]
    ) -> np.ndarray | None:
        """Describe dominant luminance edges on the local surface, ignoring its outline."""
        x, y = pixel
        radius = _TEXTURE_RADIUS_PX
        rows = slice(max(0, y - radius), y + radius + 1)
        columns = slice(max(0, x - radius), x + radius + 1)
        patch_depth = depth_m[rows, columns]
        z = depth_m[y, x]
        same_surface = np.isfinite(patch_depth) & (np.abs(patch_depth - z) < 0.02 + 0.04 * z)
        interior = cv2.erode(
            same_surface.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ).astype(bool)
        if np.count_nonzero(interior) < _MIN_TEXTURE_PIXELS:
            return None

        gray = cv2.cvtColor(image[rows, columns], cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)[interior]
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)[interior]
        xx, yy = np.mean(gx**2), np.mean(gy**2)
        energy = float(xx + yy)
        if energy < _MIN_TEXTURE_CONTRAST**2:
            return None
        return np.array([xx - yy, 2.0 * np.mean(gx * gy)]) / energy

    def _consistent_motion(self, target: _Target, world_point: np.ndarray | None) -> bool:
        velocity = target.world_velocity_m_per_frame
        if (
            not self.use_motion_prior or velocity is None
            or world_point is None or target.world_point_m is None
        ):
            return True
        speed = np.linalg.norm(velocity)
        if speed < 0.012:
            return True

        # Use recent direction as a short-lived gate, not as a permanent identity.
        direction = velocity / speed
        displacement = world_point - target.world_point_m
        along = float(displacement @ direction)
        across = np.linalg.norm(displacement - along * direction)
        slack = self._missed_frames
        # A target can reverse behind an occluder. Retain the predicted line
        # longer than the forward/backward sign of the motion estimate.
        direction_consistent = slack >= 2 or along >= -(0.022 + 0.024 * slack)
        return direction_consistent and across <= min(0.034, 0.028 + 0.0015 * slack)
