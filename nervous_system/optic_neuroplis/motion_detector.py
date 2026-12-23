from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraView:
    """Pinhole intrinsics and world pose of camera axes right, down, forward."""

    intrinsics: np.ndarray
    world_from_camera: np.ndarray
    world_position_m: np.ndarray | None = None


class MotionDetector:
    """Detect image changes between consecutive frames from one camera."""

    def __init__(
        self,
        *,
        intensity_threshold: int = 25,
        min_changed_ratio: float = 0.005,
        compensate_rotation: bool = True,
        compensate_translation: bool = True,
    ):
        if not 0 <= intensity_threshold < 255:
            raise ValueError("intensity_threshold must be in [0, 255)")
        if not 0 < min_changed_ratio <= 1:
            raise ValueError("min_changed_ratio must be in (0, 1]")
        self.intensity_threshold = intensity_threshold
        self.min_changed_ratio = min_changed_ratio
        self.compensate_rotation = compensate_rotation
        self.compensate_translation = compensate_translation
        # Pixels that changed in the latest frame, after compensating for camera motion.
        self.changed_mask: np.ndarray | None = None
        self._previous_gray: np.ndarray | None = None
        self._previous_view: CameraView | None = None
        self._previous_depth_m: np.ndarray | None = None

    def detect(
        self,
        img_bgr: np.ndarray,
        *,
        camera_view: CameraView | None = None,
        depth_m: np.ndarray | None = None,
    ) -> dict:
        """Detect changes using optional camera pose and optical-axis depth in meters."""
        if (
            img_bgr.ndim != 3
            or img_bgr.shape[2] != 3
            or img_bgr.size == 0
            or img_bgr.dtype != np.uint8
        ):
            raise ValueError("Expected a nonempty uint8 BGR image of shape (H, W, 3)")

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        previous = self._previous_gray
        current_view = camera_view if self.compensate_rotation else None
        current_depth = None
        if depth_m is not None and current_view is not None and self.compensate_translation:
            current_depth = np.asarray(depth_m, dtype=np.float32)
            if current_depth.shape != gray.shape:
                raise ValueError("Motion depth must match the RGB image height and width")
            if not np.any(np.isfinite(current_depth) & (current_depth > 0)):
                current_depth = None

        self.changed_mask = None
        if previous is None or previous.shape != gray.shape:
            self._remember(gray, current_view, current_depth)
            return {"has_motion": False, "changed_ratio": 0.0, "bbox_xywh": None}

        usable_pixels = gray.size
        previous_view = self._previous_view
        if current_view is not None and previous_view is not None:
            previous, overlap = self._align_previous(
                previous, previous_view, current_view, current_depth
            )
            usable_pixels = cv2.countNonZero(overlap)
            difference = cv2.absdiff(gray, previous)
            difference[overlap == 0] = 0
        else:
            difference = cv2.absdiff(gray, previous)
        self._remember(gray, current_view, current_depth)

        _, changed = cv2.threshold(
            difference, self.intensity_threshold, 255, cv2.THRESH_BINARY
        )
        self.changed_mask = changed > 0
        changed_ratio = cv2.countNonZero(changed) / usable_pixels if usable_pixels else 0.0
        has_motion = changed_ratio >= self.min_changed_ratio
        return {
            "has_motion": has_motion,
            "changed_ratio": changed_ratio,
            "bbox_xywh": cv2.boundingRect(changed) if has_motion else None,
        }

    def _remember(
        self, gray: np.ndarray, view: CameraView | None, depth_m: np.ndarray | None
    ) -> None:
        self._previous_gray = gray
        self._previous_depth_m = None if depth_m is None else depth_m.copy()
        self._previous_view = None if view is None else CameraView(
            view.intrinsics.copy(),
            view.world_from_camera.copy(),
            None if view.world_position_m is None else view.world_position_m.copy(),
        )

    def _align_previous(
        self,
        previous: np.ndarray,
        previous_view: CameraView,
        current_view: CameraView,
        current_depth: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        previous_position = previous_view.world_position_m
        current_position = current_view.world_position_m
        if (
            self._previous_depth_m is not None
            and current_depth is not None
            and previous_position is not None
            and current_position is not None
        ):
            translation = current_position - previous_position
            if np.linalg.norm(translation) > 1e-6:
                return self._align_depth(
                    previous, self._previous_depth_m, current_depth, previous_view,
                    current_view, translation,
                )
        return self._align_rotation(previous, previous_view, current_view)

    @staticmethod
    def _align_rotation(
        previous: np.ndarray, previous_view: CameraView, current_view: CameraView
    ) -> tuple[np.ndarray, np.ndarray]:
        """Reproject pixels in the current image into the previous camera."""
        current_to_previous = (
            previous_view.intrinsics
            @ previous_view.world_from_camera.T
            @ current_view.world_from_camera
            @ np.linalg.inv(current_view.intrinsics)
        )
        height, width = previous.shape
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        aligned = cv2.warpPerspective(previous, current_to_previous, (width, height), flags=flags)

        # Valid pixels must look forward in both frames and have full interpolation support.
        mask = np.full(previous.shape, 255, dtype=np.uint8)
        overlap = cv2.warpPerspective(mask, current_to_previous, (width, height), flags=flags)
        overlap[overlap < 255] = 0
        zx, zy, zz = current_to_previous[2]
        previous_z = zx * np.arange(width) + zy * np.arange(height)[:, None] + zz
        overlap[previous_z <= 0] = 0
        return aligned, overlap

    @staticmethod
    def _align_depth(
        previous: np.ndarray,
        previous_depth: np.ndarray,
        current_depth: np.ndarray,
        previous_view: CameraView,
        current_view: CameraView,
        translation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map the current 3D surface into the previous camera and test visibility."""
        height, width = current_depth.shape
        y, x = np.indices((height, width), dtype=np.float32)
        pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
        previous_from_world = previous_view.world_from_camera.T
        current_rays_in_previous = (
            previous_from_world @ current_view.world_from_camera
            @ np.linalg.inv(current_view.intrinsics)
        )
        valid_depth = np.isfinite(current_depth) & (current_depth > 0)
        depth = np.where(valid_depth, current_depth, 0)
        points = (
            (pixels @ current_rays_in_previous.T) * depth[..., None]
            + previous_from_world @ translation
        )
        projected = points @ previous_view.intrinsics.T
        z = points[..., 2]
        in_front = z > 1e-6
        xy = (projected[..., :2] / np.where(in_front, z, 1.0)[..., None]).astype(np.float32)
        map_x, map_y = xy[..., 0].copy(), xy[..., 1].copy()
        overlap = (
            valid_depth & in_front
            & (map_x >= 0) & (map_x <= width - 1)
            & (map_y >= 0) & (map_y <= height - 1)
        )
        map_x[~overlap] = -1
        map_y[~overlap] = -1

        aligned = cv2.remap(previous, map_x, map_y, cv2.INTER_LINEAR)
        sampled_depth = cv2.remap(previous_depth, map_x, map_y, cv2.INTER_NEAREST)
        # A surface visible now may have been hidden behind a closer surface before.
        tolerance_m = 0.015 + 0.02 * np.maximum(z, 0)
        visible = (
            np.isfinite(sampled_depth)
            & (sampled_depth > 0)
            & (sampled_depth + tolerance_m >= z)
        )
        return aligned, (overlap & visible).astype(np.uint8)
