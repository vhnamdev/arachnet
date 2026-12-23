import numpy as np

from ..arcuate_body.spatial_projection import (
    BodyCamera, low_obstacle_distance, project_attention, project_bearing_to_image,
)
from .attention_memory import AttentionMemory
from .depth_encoder import DepthEncoder
from .motion_detector import CameraView, MotionDetector
from .primary_vision import PrimaryVision
from .secondary_vision import SecondaryVision
from .shared_memory import SharedVisionMemory


# Broad changes commonly occur when the camera moves.
_MAX_LOCAL_MOTION_RATIO = 0.22
_MAX_LOCAL_MOTION_SPAN = 0.70


class VisualIntergration:
    """Process consecutive RGB frames and their accompanying depth and LiDAR."""

    def __init__(
        self,
        primary: PrimaryVision,
        secondary: SecondaryVision,
        depth: DepthEncoder,
        *,
        motion_detector: MotionDetector | None = None,
        motion_attention: bool = True,
        attention_memory: AttentionMemory | None = None,
        shared_memory: SharedVisionMemory | None = None,
    ):
        if attention_memory is not None and shared_memory is not None:
            raise ValueError("Use either attention_memory or shared_memory")
        self.primary = primary
        self.secondary = secondary
        self.depth = depth
        self.motion_detector = (
            MotionDetector() if motion_detector is None else motion_detector
        )
        self.motion_attention = motion_attention
        self.attention_memory = attention_memory
        self.shared_memory = shared_memory

    def process(
        self,
        img_bgr: np.ndarray,
        depth_m: np.ndarray,
        lidar_ranges_m: np.ndarray,
        *,
        camera_view: CameraView | None = None,
        body_camera: BodyCamera | None = None,
        clearance_depth_m: np.ndarray | None = None,
    ) -> dict:
        if img_bgr.shape[:2] != depth_m.shape:
            raise ValueError("RGB and depth must have matching height and width")

        if clearance_depth_m is not None and clearance_depth_m.shape != depth_m.shape:
            raise ValueError("Clearance depth must match the RGB-D frame")
        region_distances = self.depth.region_depths(
            depth_m if clearance_depth_m is None else clearance_depth_m
        )
        lidar_embedding, direction_distances = self.secondary(
            lidar_ranges_m, return_directions=True
        )
        motion = self.motion_detector.detect(img_bgr, camera_view=camera_view, depth_m=depth_m)
        hint = self._motion_fovea_hint(img_bgr.shape[:2], motion)
        source = "motion" if hint is not None else "laplacian"
        memory = self.attention_memory
        if self.motion_attention and memory is not None:
            had_target = memory.has_target
            tracked = memory.locate(img_bgr, depth_m, camera_view)
            if tracked is not None:
                hint, source = tracked, "memory"
            elif had_target:
                # Wait for a confirmed match before switching to an unrelated cue.
                hint, source = None, "laplacian"
            elif hint is not None:
                memory.remember(img_bgr, depth_m, camera_view, hint)
        shared = self.shared_memory
        if self.motion_attention and shared is not None:
            if camera_view is None or body_camera is None:
                raise ValueError("Shared memory needs the camera pose and its body calibration")
            memory = shared
            had_target = shared.has_target
            tracked = shared.step(img_bgr, depth_m, lidar_ranges_m, camera_view, body_camera,
                                  self.motion_detector.changed_mask)
            if tracked is not None:
                hint, source = tracked, "memory"
            elif had_target:
                hint, source = None, "laplacian"
            elif shared.select_moving:
                # The memory picks its own target, which may be outside the image.
                hint, source = None, "laplacian"
            elif hint is not None:
                shared.remember(depth_m, hint)
        if hint is None:
            img_embedding, fovea_info = self.primary(img_bgr)
        else:
            img_embedding, fovea_info = self.primary(img_bgr, fovea_hint=hint)

        result = {
            "rgb": {
                "embedding": img_embedding,
                "fovea_info": fovea_info,
                "attention_source": source,
                "attention_confidence": None if memory is None else memory.confidence,
                "attention_track_id": None if memory is None else memory.target_id,
                "object_tracks": {} if memory is None else memory.object_states,
            },
            "depth": {"region_distances_m": region_distances},
            "lidar": {
                "embedding": lidar_embedding,
                "direction_distances_m": direction_distances,
            },
            "motion": motion,
        }
        if shared is not None:
            result["surroundings"] = shared.snapshot()
            result["look_bearing_deg"] = shared.look_bearing_deg
        if body_camera is not None:
            result["spatial_attention"] = project_attention(
                depth_m,
                (fovea_info["cx"], fovea_info["cy"]),
                body_camera,
                direction_distances,
                min_depth_m=self.depth.min_depth_m,
                max_depth_m=self.depth.max_depth_m,
            )
        return result

    def look_toward_turn(
        self,
        img_bgr: np.ndarray,
        body_camera: BodyCamera,
        *,
        bearing_deg: float,
        depth_m: np.ndarray | None = None,
        ground_z_body_m: float = -0.16,
    ) -> dict | None:
        """Encode a steering crop without stepping motion detection or object memory."""
        crop_ratio = float(np.clip(0.4, self.primary.min_crop_ratio, self.primary.max_crop_ratio))
        center = project_bearing_to_image(
            bearing_deg, body_camera, img_bgr.shape[:2], crop_ratio=crop_ratio,
            elevation_deg=-12.0 if depth_m is not None else 0.0,
        )
        if center is None:
            return None
        embedding, info = self.primary(img_bgr, fovea_hint=(*center, crop_ratio))
        result = {"embedding": embedding, "fovea_info": info, "attention_source": "steering"}
        if depth_m is not None:
            if depth_m.shape != img_bgr.shape[:2]:
                raise ValueError("Steering depth must match the RGB image")
            bounds = self.primary.crop_bounds(img_bgr.shape[:2], *center, crop_ratio)
            result["low_obstacle_m"] = low_obstacle_distance(
                depth_m, body_camera, bounds, bearing_deg=bearing_deg, ground_z_body_m=ground_z_body_m
            )
        return result

    def _motion_fovea_hint(
        self, image_shape: tuple[int, int], motion: dict
    ) -> tuple[float, float, float] | None:
        bbox = motion["bbox_xywh"]
        if not self.motion_attention or bbox is None:
            return None

        height, width = image_shape
        x, y, box_width, box_height = bbox
        span = max(box_width / width, box_height / height)
        if span > _MAX_LOCAL_MOTION_SPAN or motion["changed_ratio"] > _MAX_LOCAL_MOTION_RATIO:
            return None

        cx = (x + (box_width - 1) / 2) / max(width - 1, 1)
        cy = (y + (box_height - 1) / 2) / max(height - 1, 1)
        return cx, cy, min(1.0, 1.5 * span)
