import numpy as np

from .depth_encoder import DepthEncoder
from .motion_detector import MotionDetector
from .primary_vision import PrimaryVision
from .secondary_vision import SecondaryVision


class VisualIntergration:
    """Process consecutive RGB frames and their accompanying depth and LiDAR."""

    def __init__(
        self,
        primary: PrimaryVision,
        secondary: SecondaryVision,
        depth: DepthEncoder,
        *,
        motion_detector: MotionDetector | None = None,
    ):
        self.primary = primary
        self.secondary = secondary
        self.depth = depth
        self.motion_detector = (
            MotionDetector() if motion_detector is None else motion_detector
        )

    def process(
        self,
        img_bgr: np.ndarray,
        depth_m: np.ndarray,
        lidar_ranges_m: np.ndarray,
    ) -> dict:
        if img_bgr.shape[:2] != depth_m.shape:
            raise ValueError("RGB and depth must have matching height and width")

        img_embedding, fovea_info = self.primary(img_bgr)
        region_distances = self.depth.region_depths(depth_m)
        lidar_embedding, direction_distances = self.secondary(
            lidar_ranges_m, return_directions=True
        )
        motion = self.motion_detector.detect(img_bgr)

        return {
            "rgb": {"embedding": img_embedding, "fovea_info": fovea_info},
            "depth": {"region_distances_m": region_distances},
            "lidar": {
                "embedding": lidar_embedding,
                "direction_distances_m": direction_distances,
            },
            "motion": motion,
        }
