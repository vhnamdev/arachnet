"""Test how a target is chosen by motion among two to four props all around the robot.

`camera` starts from the largest image change, as before. `shared` uses motion that the
LiDAR measures in every direction, confirmed by the camera where it can see. Nothing from
the simulator reaches either version except sensor readings and the robot pose.
"""

import argparse
import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from xml.etree.ElementTree import SubElement, fromstring, tostring

import cv2
import mujoco
import numpy as np
import torch

from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.motion_detector import CameraView
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.shared_memory import SharedVisionMemory
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.octopod import _model_xml
from simulation.vision_sensors import LIDAR_SITE_NAME, MuJoCoVisionSensors

from .lidar_stress import _Odometry, _rotation
from .random_occlusion import _HEIGHT, _PROP_Z_M, _WIDTH, _camera_route, _primary_vision, _wilson


CAMERAS = ("fixed", "walking")
# Where the moving props are. In `passing` one mover crosses in front of a still prop,
# which is covered and uncovered. In `none` every prop stands still.
LAYOUTS = ("in_view", "out_of_view", "both", "passing", "none")
SYSTEMS = ("camera", "shared")
FRAMES = 45
# LiDAR noise in meters and odometry error as a fraction of each motion step.
CONDITIONS = {"normal": (0.01, 0.0), "noisy": (0.02, 0.0), "drift": (0.01, 0.10)}
_VIEW_LIMIT = math.radians(24)
_OUTSIDE_LIMIT = math.radians(55)


def _scene_model(half_widths, colors):
    root = fromstring(_model_xml("flat"))
    world = root.find("worldbody")
    SubElement(world, "geom", type="box", pos="2.6 0 .36", size=".05 1.6 .50",
               rgba=".23 .27 .31 1", contype="0", conaffinity="0")
    for index, (half_width, color) in enumerate(zip(half_widths, colors)):
        body = SubElement(world, "body", name=f"prop{index}", mocap="true", pos="1 0 .23")
        SubElement(body, "geom", type="cylinder", size=f"{half_width} .09",
                   rgba=" ".join(f"{c:.2f}" for c in color) + " 1", contype="0", conaffinity="0")
    return mujoco.MjModel.from_xml_string(tostring(root, encoding="unicode"))


def make_scene(seed, camera, layout):
    """Return the model, robot route, prop paths, first moving frame and mover flags."""
    rng = np.random.default_rng(seed)
    count = int(rng.integers(2, 5))
    movers = 0 if layout == "none" else 2 if layout == "both" else 1 if layout == "passing" else int(rng.integers(1, 3))
    movers = min(movers, count)
    moving = np.arange(count) < movers
    half_widths = rng.uniform(0.04, 0.11, count)
    model = _scene_model(half_widths, rng.uniform(0.05, 0.95, (count, 3)))
    qpos, position, heading = _camera_route(model, camera, FRAMES, rng)
    start = int(rng.integers(8, 16))
    for _ in range(4000):
        paths = np.empty((count, FRAMES, 2))
        for index in range(count):
            inside = layout == "in_view" or (layout == "both" and index == 0)
            if moving[index]:
                bearing = (rng.uniform(-_VIEW_LIMIT, _VIEW_LIMIT) if inside
                           else rng.uniform(_OUTSIDE_LIMIT, 2 * math.pi - _OUTSIDE_LIMIT))
            else:
                bearing = rng.uniform(-math.pi, math.pi)
            distance = rng.uniform(0.75, 1.7)
            angle = heading[0] + bearing
            at = position[0, :2] + distance * np.array([math.cos(angle), math.sin(angle)])
            speed = rng.uniform(0.012, 0.03) if moving[index] else 0.0
            course = rng.uniform(-math.pi, math.pi)
            step = speed * np.array([math.cos(course), math.sin(course)])
            paths[index] = at + np.maximum(np.arange(FRAMES) - start, 0)[:, None] * step
        if layout == "passing":
            # Prop 1 stands behind the middle of the path of prop 0.
            angle = heading[0] + rng.uniform(-_VIEW_LIMIT, _VIEW_LIMIT) / 2
            forward = np.array([math.cos(angle), math.sin(angle)])
            across = np.array([-forward[1], forward[0]]) * rng.choice((-1, 1))
            near, behind = rng.uniform(0.75, 1.1), rng.uniform(0.32, 0.6)
            travel = np.maximum(np.arange(FRAMES) - start, 0) * rng.uniform(0.018, 0.03)
            shift = travel - travel[-1] * rng.uniform(0.4, 0.6)
            paths[0] = position[0, :2] + near * forward + shift[:, None] * across
            paths[1] = position[0, :2] + (near + behind) * forward
        offsets = paths - position[None, :, :2]
        distance = np.linalg.norm(offsets, axis=2)
        bearing = np.arctan2(offsets[..., 1], offsets[..., 0]) - heading
        bearing = np.abs((bearing + np.pi) % (2 * np.pi) - np.pi)
        if distance.min() < 0.55 or distance.max() > 2.1 or paths[..., 0].max() > 2.4:
            continue
        gaps = [np.linalg.norm(paths[a] - paths[b], axis=1).min()
                for a in range(count) for b in range(a)]
        if min(gaps) < 0.30:
            continue
        first_in = np.array([layout in ("in_view", "passing") or (layout == "both" and i == 0)
                             for i in range(count)])
        if moving.any():
            view = bearing[moving]
            if (view[first_in[moving]] > _VIEW_LIMIT).any():
                continue
            if (view[~first_in[moving]] < math.radians(45)).any():
                continue
        return model, qpos, paths, start, moving, half_widths
    raise RuntimeError(f"No valid geometry for seed {seed}")


@torch.inference_mode()
def run_scene(spec, *, trace=None):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    model, route, paths, start, moving, half_widths = make_scene(*spec[:3])
    noise, scale_error = CONDITIONS[spec[3]]
    odometry = _Odometry(scale_error, spec[0])
    data = mujoco.MjData(model)
    mocap = [model.body(f"prop{i}").mocapid[0] for i in range(len(paths))]
    lidar_body = model.site(LIDAR_SITE_NAME).pos.copy()
    modules = _primary_vision(False), SecondaryVision().eval(), DepthEncoder(.05, 5)
    memories = {name: SharedVisionMemory(lidar_body, range_noise_m=noise,
                                         select_moving=name == "shared") for name in SYSTEMS}
    pipelines = {name: VisualIntergration(*modules, shared_memory=memory)
                 for name, memory in memories.items()}
    picks = {name: [] for name in SYSTEMS}
    bearing_errors = []
    rng = np.random.default_rng(100_000 + spec[0])
    with MuJoCoVisionSensors(model, width=_WIDTH, height=_HEIGHT) as sensors:
        for index, qpos in enumerate(route):
            data.qpos[:] = qpos
            for prop, path in enumerate(paths):
                data.mocap_pos[mocap[prop]] = (*path[index], _PROP_Z_M)
            frame = sensors.capture(data)
            ranges = frame.lidar_ranges_m + noise * rng.standard_normal(len(frame.lidar_ranges_m))
            view, camera = frame.camera_view, frame.body_camera
            body = view.world_from_camera @ camera.body_from_camera.T
            offset = body @ (lidar_body - camera.position_body_m)
            origin = view.world_position_m + offset
            yaw = math.atan2(body[1, 0], body[0, 0])
            correction, estimate = odometry.step(yaw, origin[:2])
            turn = np.eye(3)
            turn[:2, :2] = _rotation(correction)
            position = np.array([*estimate, origin[2]]) - turn @ offset
            believed = CameraView(view.intrinsics, turn @ view.world_from_camera, position)
            for name, pipeline in pipelines.items():
                result = pipeline.process(frame.img_bgr, frame.depth_m, ranges,
                                          camera_view=believed, body_camera=camera)
                memory = memories[name]
                pick = "."
                if memory.has_target:
                    at = memory.objects[memory.target_id].position_m
                    # Score in the true world frame. The memory only knows the believed one.
                    at = origin[:2] + turn[:2, :2].T @ (at - estimate)
                    errors = np.linalg.norm(paths[:, index] - at, axis=1) - half_widths
                    prop = int(np.argmin(errors))
                    pick = str(prop) if errors[prop] < 0.10 else "b"
                    look = result["look_bearing_deg"]
                    if name == "shared" and look is not None and pick != "b":
                        x, y = np.linalg.solve(body[:2, :2], paths[prop, index] - origin[:2])
                        bearing_errors.append(abs(math.remainder(
                            look - math.degrees(math.atan2(y, x)), 360)))
                picks[name].append(pick)
            if trace is not None:
                trace.append((index, memories["shared"]))
    row = {"seed": spec[0], "camera": spec[1], "layout": spec[2], "condition": spec[3], "props": len(paths),
           "movers": int(moving.sum()), "motion_starts": start,
           "look_error_deg": round(float(np.median(bearing_errors)), 2) if bearing_errors else ""}
    mover = {str(i) for i in np.flatnonzero(moving)}
    for name in SYSTEMS:
        chosen = [(i, p) for i, p in enumerate(picks[name]) if p != "."]
        first_frame, first = chosen[0] if chosen else (None, ".")
        kind = ("none" if first == "." else "moving" if first in mover and first_frame >= start
                else "background" if first == "b" else "still")
        row[f"{name}_first"] = kind
        row[f"{name}_delay"] = first_frame - start if kind == "moving" else ""
        row[f"{name}_kept"] = int(kind == "moving" and picks[name][-1] == first)
        row[f"{name}_picks"] = "".join(picks[name])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cell", type=int, default=20)
    parser.add_argument("--seed", type=int, default=12_000)
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1),
                        help="Parallel processes; each can need about 1 GB of memory")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    cells = [(camera, layout) for camera in CAMERAS for layout in LAYOUTS]
    # Every condition reuses the same scenes.
    specs = [(args.seed + i, *cell, condition) for condition in args.conditions
             for i, cell in enumerate(cell for cell in cells for _ in range(args.per_cell))]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(run_scene, specs))
    print("First choice: moving / still / background / none (95% CI of the right answer), "
          "kept to the end, median delay in frames")
    for condition, camera, layout in [(c, *cell) for c in args.conditions for cell in cells]:
        items = [r for r in rows if (r["condition"], r["camera"], r["layout"])
                 == (condition, camera, layout)]
        print(f"[{condition}, {camera}, movers {layout}] n={len(items)}")
        for name in SYSTEMS:
            counts = [sum(r[f"{name}_first"] == kind for r in items)
                      for kind in ("moving", "still", "background", "none")]
            right = counts[3] if layout == "none" else counts[0]
            low, high = _wilson(right, len(items))
            delays = [r[f"{name}_delay"] for r in items if r[f"{name}_delay"] != ""]
            print(f"  {name:7} {'/'.join(map(str, counts))} ({low:.0f}-{high:.0f}%) "
                  f"kept {sum(r[f'{name}_kept'] for r in items)}, "
                  f"delay {np.median(delays) if delays else '-'}")
    errors = [r["look_error_deg"] for r in rows if r["look_error_deg"] != ""]
    if errors:
        print(f"Look direction error: median {np.median(errors):.1f} deg, max {max(errors):.1f} deg")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
