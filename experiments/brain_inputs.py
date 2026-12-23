"""Compare what the brain is told about its target with the truth in MuJoCo scenes.

The scenes are those of `target_selection`, with moving and still cylinders 8-22 cm wide.
The action rule is applied to both, which shows how often vision errors change the action.
"""

import argparse
from collections import Counter
import math

import cv2
import mujoco
import numpy as np
import torch

from core.action_rules import ActionRules
from interfaces.sensory import VisionPercepts
from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.shared_memory import SharedVisionMemory
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.vision_sensors import LIDAR_SITE_NAME, MuJoCoVisionSensors

from .random_occlusion import _HEIGHT, _PROP_Z_M, _WIDTH, _primary_vision
from .target_selection import CAMERAS, make_scene


_FRAME_S = 0.2
_SETTLED_FRAMES = 8


@torch.inference_mode()
def run_scene(seed: int, camera_mode: str, layout: str, noise_m: float) -> list[dict]:
    model, route, paths, start, _, half_widths = make_scene(seed, camera_mode, layout)
    data = mujoco.MjData(model)
    mocap = [model.body(f"prop{i}").mocapid[0] for i in range(len(paths))]
    lidar_body = model.site(LIDAR_SITE_NAME).pos.copy()
    memory = SharedVisionMemory(lidar_body, range_noise_m=noise_m, select_moving=True)
    vision = VisualIntergration(_primary_vision(False), SecondaryVision().eval(),
                                DepthEncoder(.05, 5), shared_memory=memory)
    reader, rules, rows = VisionPercepts(_FRAME_S), ActionRules(), []
    rng = np.random.default_rng(100_000 + seed)
    held = 0
    with MuJoCoVisionSensors(model, width=_WIDTH, height=_HEIGHT) as sensors:
        for index, qpos in enumerate(route):
            data.qpos[:] = qpos
            for prop, path in enumerate(paths):
                data.mocap_pos[mocap[prop]] = (*path[index], _PROP_Z_M)
            frame = sensors.capture(data)
            ranges = frame.lidar_ranges_m + noise_m * rng.standard_normal(len(frame.lidar_ranges_m))
            view, camera = frame.camera_view, frame.body_camera
            vision.process(frame.img_bgr, frame.depth_m, ranges, camera_view=view, body_camera=camera)
            target = next((p for p in reader.read(memory, view, camera) if p.is_target), None)
            held = 0 if target is None else held + 1
            # Skip the frames in which the speed estimate still spans the start of motion.
            if held <= _SETTLED_FRAMES or index < start + _SETTLED_FRAMES:
                continue
            at = memory.objects[memory.target_id].position_m
            prop = int(np.argmin(np.linalg.norm(paths[:, index] - at, axis=1) - half_widths))
            body = view.world_from_camera @ camera.body_from_camera.T
            origin = view.world_position_m + body @ (lidar_body - camera.position_body_m)
            offset = paths[prop, index] - origin[:2]
            local = np.linalg.solve(body[:2, :2], offset)
            distance = float(np.linalg.norm(offset))
            velocity = (paths[prop, index] - paths[prop, index - 1]) / _FRAME_S
            closing = float(-velocity @ offset / distance)
            shared = {"in_view": target.in_view, "certainty": target.certainty}
            rows.append({
                "bearing_deg": abs(math.degrees(math.remainder(
                    target.bearing_rad - math.atan2(local[1], local[0]), math.tau))),
                "distance_m": abs(target.distance_m - distance),
                "speed_m_s": abs(target.speed_m_s - float(np.linalg.norm(velocity))),
                "closing_m_s": abs(target.closing_m_s - closing),
                "width_m": (None if target.width_m is None
                            else abs(target.width_m - 2 * half_widths[prop])),
                "told": rules.choose(distance_m=target.distance_m, closing_m_s=target.closing_m_s,
                                     width_m=target.width_m, **shared),
                "true": rules.choose(distance_m=distance, closing_m_s=closing,
                                     width_m=2 * half_widths[prop], **shared),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=30_000)
    parser.add_argument("--per-cell", type=int, default=5)
    parser.add_argument("--noise", type=float, default=0.01, help="LiDAR noise in meters")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cells = [(camera, layout) for camera in CAMERAS for layout in ("in_view", "out_of_view")]
    scenes = [run_scene(args.seed + i, *cell, args.noise)
              for i, cell in enumerate(cell for cell in cells for _ in range(args.per_cell))]
    rows = [row for scene in scenes for row in scene]
    print(f"{len(scenes)} scenes, {sum(map(bool, scenes))} with a settled target, {len(rows)} frames")
    for name in ("bearing_deg", "distance_m", "speed_m_s", "closing_m_s", "width_m"):
        errors = [row[name] for row in rows if row[name] is not None]
        print(f"  {name:12} error median {np.median(errors):.3f}, "
              f"95th percentile {np.percentile(errors, 95):.3f} (n={len(errors)})")
    same = sum(row["told"] == row["true"] for row in rows)
    print(f"  same action as with true values: {same}/{len(rows)}")
    print("  (true, told):", dict(Counter((row["true"], row["told"]) for row in rows)))


if __name__ == "__main__":
    main()
