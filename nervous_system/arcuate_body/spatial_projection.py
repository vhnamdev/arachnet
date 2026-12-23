"""Represent a camera focus in the same body-frame sectors as LiDAR."""

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from ..optic_neuroplis.secondary_vision import LIDAR_DIRECTIONS, lidar_sector_index


@dataclass(frozen=True)
class BodyCamera:
    """Intrinsics and camera pose in the body frame (forward, left, up)."""

    intrinsics: np.ndarray
    body_from_camera: np.ndarray
    position_body_m: np.ndarray


def project_bearing_to_image(
    bearing_deg: float,
    camera: BodyCamera,
    image_shape: tuple[int, int],
    *,
    crop_ratio: float,
    elevation_deg: float = 0.0,
) -> tuple[float, float] | None:
    """Project a body-frame direction and keep the requested crop inside the image."""
    heading = math.radians(bearing_deg)
    elevation = math.radians(elevation_deg)
    body_ray = np.array([
        math.cos(elevation) * math.cos(heading),
        math.cos(elevation) * math.sin(heading),
        math.sin(elevation),
    ])
    camera_ray = camera.body_from_camera.T @ body_ray
    if camera_ray[2] <= 1e-9:
        return None

    pixel = camera.intrinsics @ camera_ray
    height, width = image_shape
    center = pixel[:2] / pixel[2] / np.maximum([width - 1, height - 1], 1)
    cx, cy = np.clip(center, crop_ratio / 2.0, 1.0 - crop_ratio / 2.0)
    return float(cx), float(cy)


def low_obstacle_distance(
    depth_m: np.ndarray,
    camera: BodyCamera,
    crop_bounds: tuple[int, int, int, int],
    *,
    bearing_deg: float,
    ground_z_body_m: float,
) -> float | None:
    """Find supported low obstacles in a local corridor over a level floor."""
    x1, y1, x2, y2 = crop_bounds
    roi = depth_m[y1:y2, x1:x2]
    y, x = np.nonzero(np.isfinite(roi) & (roi >= 0.05) & (roi <= 1.2))
    if x.size == 0:
        return None

    pixels = np.column_stack((x + x1, y + y1, np.ones_like(x)))
    rays = np.linalg.solve(camera.intrinsics, pixels.T).T
    points = (rays * roi[y, x, None]) @ camera.body_from_camera.T + camera.position_body_m
    heading = math.radians(bearing_deg)
    direction = np.array([math.cos(heading), math.sin(heading)])
    along = points[:, :2] @ direction
    across = points[:, :2] @ np.array([-direction[1], direction[0]])
    height = points[:, 2] - ground_z_body_m
    in_corridor = (
        (along >= 0.12) & (along <= 0.85) & (np.abs(across) <= 0.24)
        & (height >= 0.04) & (height <= 0.20)
    )
    # Require spatial support before using the depth to change a movement command.
    if np.count_nonzero(in_corridor) < 12:
        return None
    return float(np.percentile(along[in_corridor], 10))


def project_attention(
    depth_m: np.ndarray,
    center_xy: tuple[float, float],
    camera: BodyCamera,
    lidar_distances_m: Mapping[str, float | None],
    *,
    min_depth_m: float,
    max_depth_m: float,
) -> dict | None:
    """Project the surface at a normalized image focus, when its depth is valid."""
    if depth_m.ndim != 2 or depth_m.size == 0:
        raise ValueError("Expected a nonempty 2D depth image")
    cx, cy = center_xy
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        raise ValueError("Expected a normalized focus center")

    height, width = depth_m.shape
    u = cx * (width - 1)
    v = cy * (height - 1)
    x, y = round(u), round(v)
    seed_depth = float(depth_m[y, x])
    if not min_depth_m <= seed_depth <= max_depth_m:
        return None

    # Keep nearby samples from the same depth surface as the focus pixel.
    neighborhood = depth_m[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
    tolerance_m = max(0.02, 0.04 * seed_depth)
    close = (
        (neighborhood >= min_depth_m)
        & (neighborhood <= max_depth_m)
        & (np.abs(neighborhood - seed_depth) <= tolerance_m)
    )
    z = float(np.median(neighborhood[close]))
    ray = np.linalg.solve(camera.intrinsics, np.array([u, v, 1.0]))
    point = camera.position_body_m + camera.body_from_camera @ (z * ray)
    horizontal_range = math.hypot(point[0], point[1])
    if horizontal_range <= 1e-9:
        return None

    bearing = math.atan2(point[1], point[0])
    sector = LIDAR_DIRECTIONS[int(lidar_sector_index(bearing / math.tau))]
    return {
        "point_body_m": tuple(map(float, point)),
        "bearing_deg": math.degrees(bearing),
        "horizontal_range_m": horizontal_range,
        "sector": sector,
        "lidar_distance_m": lidar_distances_m.get(sector),
    }
