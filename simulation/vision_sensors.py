"""Read synchronized RGB-D and body-frame LiDAR from a MuJoCo pose."""

from dataclasses import dataclass
import math

import mujoco
import numpy as np

from nervous_system.arcuate_body.spatial_projection import BodyCamera
from nervous_system.optic_neuroplis.motion_detector import CameraView


RGBD_CAMERA_NAME = "front_rgbd"
LIDAR_SITE_NAME = "lidar_2d"
ROBOT_GEOM_GROUP = 1


@dataclass(frozen=True)
class VisionFrame:
    time_s: float
    img_bgr: np.ndarray
    depth_m: np.ndarray
    lidar_ranges_m: np.ndarray
    camera_view: CameraView
    body_camera: BodyCamera


class MuJoCoVisionSensors:
    """Capture a color/depth pair and one full scan at the current pose."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        width: int = 320,
        height: int = 240,
        num_beams: int = 360,
        lidar_max_range_m: float = 12.0,
    ):
        if num_beams <= 0:
            raise ValueError("num_beams must be positive")
        if not math.isfinite(lidar_max_range_m) or lidar_max_range_m <= 0:
            raise ValueError("lidar_max_range_m must be finite and positive")

        self._model = model
        self._camera_id = model.camera(RGBD_CAMERA_NAME).id
        self._camera_body_id = model.cam_bodyid[self._camera_id]
        fovy_rad = math.radians(model.cam_fovy[self._camera_id])
        focal_length_px = 0.5 * height / math.tan(fovy_rad / 2.0)
        self._intrinsics = np.array([
            [focal_length_px, 0, (width - 1) / 2],
            [0, focal_length_px, (height - 1) / 2],
            [0, 0, 1],
        ])
        self._lidar_id = model.site(LIDAR_SITE_NAME).id
        self._lidar_max_range_m = lidar_max_range_m
        # Use a separate data buffer so capture does not update physics contacts.
        self._pose = mujoco.MjData(model)
        angles = np.arange(num_beams) * (math.tau / num_beams)
        self._local_rays = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(num_beams)))
        self._scan_groups = np.ones(mujoco.mjNGROUP, dtype=np.uint8)
        self._scan_groups[ROBOT_GEOM_GROUP] = 0
        self._renderer = mujoco.Renderer(model, width=width, height=height)

    def capture(self, data: mujoco.MjData) -> VisionFrame:
        """Read BGR, camera Z depth in meters, and LiDAR ranges in meters."""
        np.copyto(self._pose.qpos, data.qpos)
        np.copyto(self._pose.mocap_pos, data.mocap_pos)
        np.copyto(self._pose.mocap_quat, data.mocap_quat)
        mujoco.mj_kinematics(self._model, self._pose)
        mujoco.mj_camlight(self._model, self._pose)

        self._renderer.update_scene(self._pose, camera=self._camera_id)
        img_bgr = np.ascontiguousarray(self._renderer.render()[..., ::-1])
        self._renderer.enable_depth_rendering()
        try:
            depth_m = self._renderer.render()
        finally:
            self._renderer.disable_depth_rendering()

        # MuJoCo uses right, up, backward. Image projection uses right, down, forward.
        world_from_camera = self._pose.cam_xmat[self._camera_id].reshape(3, 3) * np.array(
            [1.0, -1.0, -1.0]
        )
        camera_position = self._pose.cam_xpos[self._camera_id].copy()
        body_from_world = self._pose.xmat[self._camera_body_id].reshape(3, 3).T
        body_position = self._pose.xpos[self._camera_body_id]
        return VisionFrame(
            time_s=float(data.time),
            img_bgr=img_bgr,
            depth_m=depth_m,
            lidar_ranges_m=self._scan_lidar(),
            camera_view=CameraView(
                intrinsics=self._intrinsics.copy(),
                world_from_camera=world_from_camera,
                world_position_m=camera_position,
            ),
            body_camera=BodyCamera(
                intrinsics=self._intrinsics.copy(),
                body_from_camera=body_from_world @ world_from_camera,
                position_body_m=body_from_world @ (camera_position - body_position),
            ),
        )

    def _scan_lidar(self) -> np.ndarray:
        # Ray 0 points along local +x. Angles increase toward local +y.
        rotation = self._pose.site_xmat[self._lidar_id].reshape(3, 3)
        world_rays = self._local_rays @ rotation.T
        count = len(world_rays)
        geom_ids = np.empty(count, dtype=np.int32)
        distances = np.empty(count, dtype=np.float64)
        mujoco.mj_multiRay(
            self._model,
            self._pose,
            self._pose.site_xpos[self._lidar_id],
            world_rays.ravel(),
            self._scan_groups,
            True,
            -1,
            geom_ids,
            distances,
            None,
            count,
            self._lidar_max_range_m,
        )
        valid = (distances >= 0) & (distances <= self._lidar_max_range_m)
        return np.where(valid, distances, np.inf).astype(np.float32)

    def close(self) -> None:
        self._renderer.close()

    def __enter__(self) -> "MuJoCoVisionSensors":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
