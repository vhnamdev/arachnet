"""Stress the LiDAR tracker with a decoy behind the occluder and with pose drift.

Decoy scenes: the target stops behind a wide block, another prop comes out on the far
side, and the target later returns the way it came. Drift scenes reuse the scenes of
lidar_tracking, but both trackers receive a robot pose that accumulates error.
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

from nervous_system.optic_neuroplis.attention_memory import AttentionMemory
from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.motion_detector import CameraView
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.shape_tracks import (
    ShapeTracks, depth_points, scan_points, surface_features,
)
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.octopod import OctopodSimulation, _model_xml
from simulation.vision_sensors import LIDAR_SITE_NAME, MuJoCoVisionSensors, RGBD_CAMERA_NAME

from .attention_identity import _attended_label, _body_labels, _labels
from .lidar_tracking import _FRONT_M, _outcome, make_turning_scene
from .motion_occlusion import _add_stripes
from .random_occlusion import (
    _HEIGHT, _PROP_Z_M, _SEED_FRAME, _WIDTH, _models, _primary_vision, _specs, _wilson, make_scene,
)


LIDAR_NOISE_M = 0.01
DECOYS = ("no_decoy", "same_width", "narrow")
_DECOY_HALF_WIDTH_M = {
    "no_decoy": 0.075, "same_width": 0.075, "narrow": 0.04, "other_color": 0.075, "other_stripes": 0.075,
}
# Odometry error as a fraction of each motion step, plus a small random walk.
DRIFT = (0.0, 0.02, 0.05, 0.10, 0.20)
_WALK_YAW_RAD, _WALK_POSITION_M = math.radians(0.1), 0.001


def _decoy_model(cover_width_m, decoy):
    decoy_half_width_m = _DECOY_HALF_WIDTH_M[decoy]
    world_root = fromstring(_model_xml("flat"))
    world = world_root.find("worldbody")
    SubElement(world, "geom", type="box", pos="2.35 0 .36", size=".05 1.45 .50",
               rgba=".23 .27 .31 1", contype="0", conaffinity="0")
    for name, half_width in (("target", 0.075), ("distractor", decoy_half_width_m)):
        body = SubElement(world, "body", name=name, mocap="true", pos="1 0 .23")
        is_decoy = name == "distractor"
        color = ".15 .30 .95 1" if is_decoy and decoy == "other_color" else "1 .22 .08 1"
        stripe = ".05 .08 .35 1" if is_decoy and decoy == "other_color" else ".41 .06 .015 1"
        SubElement(body, "geom", type="box", size=f".06 {half_width} .09",
                   rgba=color, contype="0", conaffinity="0")
        if is_decoy and decoy == "other_stripes":
            _add_stripes(body, vertical=False)
            continue
        for offset in (-0.046, -0.012, 0.022, 0.056):
            if abs(offset) < half_width - 0.01:
                SubElement(body, "geom", type="box", pos=f"-0.061 {offset} 0", size=".001 .005 .080",
                           rgba=stripe, contype="0", conaffinity="0")
    cover = SubElement(world, "body", name="cover", mocap="true", pos=".8 0 .23")
    SubElement(cover, "geom", type="box", size=f".04 {cover_width_m / 2} .20",
               rgba=".1 .68 .2 1", contype="0", conaffinity="0")
    return mujoco.MjModel.from_xml_string(tostring(world_root, encoding="unicode"))


def make_decoy_scene(seed, decoy):
    """Draw the same geometry for every decoy type, so conditions differ only in the decoy."""
    rng = np.random.default_rng(seed)
    cover_width = rng.uniform(0.34, 0.46)
    target_x, gap = 0.17 + rng.uniform(0.85, 1.15), rng.uniform(0.18, 0.28)
    side = rng.choice((-1, 1))
    speeds = rng.uniform(0.015, 0.03, size=3)
    wait, later = int(rng.integers(3, 13)), int(rng.integers(6, 15))
    cover_y = rng.uniform(-0.12, 0.12)
    model = _decoy_model(cover_width, decoy)
    sim = OctopodSimulation(model=model)
    for _ in range(250):
        sim.step("stop")
    camera_x = sim.data.qpos[0] + 0.17
    scale = (target_x - camera_x) / (target_x - gap - camera_x)
    middle, reach = cover_y * scale, cover_width / 2 * scale
    target_in = middle + side * (reach - 0.095)
    target_out = middle + side * (reach + 0.30)
    decoy_in = middle - side * (reach - _DECOY_HALF_WIDTH_M[decoy] - 0.02)
    decoy_out = middle - side * (reach + 0.25)

    def travel(start, end, speed):
        steps = max(1, math.ceil(abs(end - start) / speed))
        return np.linspace(start, end, steps + 1)[1:]

    enter = np.concatenate(([target_out] * 3, travel(target_out, target_in, speeds[0])))
    decoy_leaves = len(enter) + wait
    target_leaves = decoy_leaves + later
    back = travel(target_in, target_out, speeds[1])
    target_y = np.concatenate((enter, np.full(wait + later, target_in), back, [target_out] * 5))
    distractor_y = np.full(len(target_y), decoy_in)
    if decoy != "no_decoy":
        leave = travel(decoy_in, decoy_out, speeds[2])
        distractor_y[decoy_leaves:] = decoy_out
        end = min(len(target_y), decoy_leaves + len(leave))
        distractor_y[decoy_leaves:end] = leave[:end - decoy_leaves]
    positions = {
        "target": np.column_stack((np.full(len(target_y), target_x), target_y)),
        "distractor": np.column_stack((np.full(len(target_y), target_x), distractor_y)),
        "cover": np.tile((target_x - gap, cover_y), (len(target_y), 1)),
    }
    qpos = np.repeat(sim.data.qpos[None], len(target_y), axis=0)
    return model, qpos, positions, {"decoy_leaves": decoy_leaves, "target_leaves": target_leaves}


def _shared_scene(spec):
    model, _ = _models()
    scene = make_turning_scene(model, spec[0]) if spec[1] == "turning" else make_scene(model, *spec)
    count = len(scene.qpos)
    return model, scene.qpos, {
        "target": np.column_stack((np.full(count, scene.target_x_m), scene.target_y_m)),
        "distractor": np.column_stack((
            np.full(count, scene.target_x_m - scene.depth_gap_m), scene.distractor_y_m)),
    }, {"decoy_leaves": -1, "target_leaves": -1}


class _Odometry:
    """Estimate a planar pose by summing motion steps that carry a scale error."""

    def __init__(self, scale_error, seed):
        rng = np.random.default_rng(200_000 + seed)
        self.rng, self.active = rng, scale_error > 0
        self.yaw_scale = 1 + scale_error * rng.choice((-1, 1))
        self.position_scale = 1 + scale_error * rng.choice((-1, 1))
        self.true = self.yaw = self.position = None

    def step(self, yaw, position):
        """Return the yaw correction and the estimated position of the LiDAR."""
        if self.true is None:
            self.yaw, self.position = yaw, position.copy()
        elif self.active:
            turned = math.remainder(yaw - self.true[0], 2 * math.pi)
            local = _rotation(-self.true[0]) @ (position - self.true[1])
            local = local * self.position_scale + self.rng.normal(0, _WALK_POSITION_M, 2)
            self.position = self.position + _rotation(self.yaw) @ local
            self.yaw += turned * self.yaw_scale + self.rng.normal(0, _WALK_YAW_RAD)
        else:
            self.yaw, self.position = yaw, position.copy()
        self.true = (yaw, position.copy())
        return self.yaw - yaw, self.position


def _rotation(angle):
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


@torch.inference_mode()
def run_scene(spec, *, trace=None):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    decoy = spec[1] in DECOYS
    model, route, positions, timing = make_decoy_scene(*spec[:2]) if decoy else _shared_scene(spec)
    levels = (0.0,) if decoy else DRIFT
    data = mujoco.MjData(model)
    bodies = {name: model.body(name).id for name in ("target", "distractor")}
    mocap = {name: model.body(name).mocapid[0] for name in positions}
    lidar_body = model.site(LIDAR_SITE_NAME).pos.copy()
    primary, secondary, encoder = _primary_vision(False), SecondaryVision().eval(), DepthEncoder(.05, 5)
    memories = {level: AttentionMemory() for level in levels}
    pipelines = {
        level: VisualIntergration(primary, secondary, encoder, attention_memory=memories[level])
        for level in levels
    }
    trackers = {level: ShapeTracks() for level in levels}
    odometry = {level: _Odometry(level, spec[0]) for level in levels}
    chosen, camera_ids = {}, {level: [] for level in levels}
    camera_labels, lidar_labels = ({level: [] for level in levels} for _ in range(2))
    rng = np.random.default_rng(100_000 + spec[0])
    in_image, yaw_error, position_error = [], dict.fromkeys(levels, 0.0), dict.fromkeys(levels, 0.0)
    with (
        MuJoCoVisionSensors(model, width=_WIDTH, height=_HEIGHT) as sensors,
        mujoco.Renderer(model, width=_WIDTH, height=_HEIGHT) as renderer,
    ):
        renderer.enable_segmentation_rendering()
        for index, qpos in enumerate(route):
            data.qpos[:] = qpos
            for name, path in positions.items():
                data.mocap_pos[mocap[name]] = (*path[index], _PROP_Z_M)
            frame = sensors.capture(data)
            labels = _body_labels(_labels(model, data, renderer), model)
            in_image.append(int(np.count_nonzero(labels == bodies["target"])))
            camera, view = frame.body_camera, frame.camera_view
            body_rotation = view.world_from_camera @ camera.body_from_camera.T
            true_origin = view.world_position_m + body_rotation @ (lidar_body - camera.position_body_m)
            true_rotation = body_rotation[:2, :2]
            yaw = math.atan2(true_rotation[1, 0], true_rotation[0, 0])
            truth = {
                name: true_rotation.T @ (positions[name][index] - (_FRONT_M, 0) - true_origin[:2])
                for name in bodies
            }
            noise = LIDAR_NOISE_M * rng.standard_normal(len(frame.lidar_ranges_m))
            points = scan_points(frame.lidar_ranges_m + noise)
            sliced = depth_points(frame.depth_m, camera.intrinsics, camera.body_from_camera,
                                  camera.position_body_m, lidar_body)
            if index == _SEED_FRAME:
                ys, xs = np.nonzero(labels == bodies["target"])
                nearest = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
                x, y = xs[nearest], ys[nearest]
            for level in levels:
                correction, origin = odometry[level].step(yaw, true_origin[:2])
                turn = np.eye(3)
                turn[:2, :2] = _rotation(correction)
                estimated = turn @ body_rotation
                height = np.array([*origin, true_origin[2]])
                seen = CameraView(
                    view.intrinsics, estimated @ camera.body_from_camera,
                    height + estimated @ (camera.position_body_m - lidar_body),
                )
                yaw_error[level] = max(yaw_error[level], abs(math.degrees(correction)))
                position_error[level] = max(
                    position_error[level], float(np.linalg.norm(origin - true_origin[:2])))
                result = pipelines[level].process(
                    frame.img_bgr, frame.depth_m, frame.lidar_ranges_m, camera_view=seen)
                camera_labels[level].append(
                    _attended_label(result, labels, bodies["target"], bodies["distractor"]))

                rotation, tracker = estimated[:2, :2], trackers[level]
                features = surface_features(
                    points, rotation, origin, wraps=True, range_noise_m=LIDAR_NOISE_M)
                tracker.update(features, rotation, origin)
                if index == _SEED_FRAME:
                    memories[level].remember(
                        frame.img_bgr, frame.depth_m, seen,
                        (x / (_WIDTH - 1), y / (_HEIGHT - 1), 0.35))
                    ray = np.linalg.solve(view.intrinsics, [x, y, 1.0]) * frame.depth_m[y, x]
                    point = seen.world_position_m + seen.world_from_camera @ ray
                    offered = surface_features(
                        sliced, rotation, origin, viewpoint=(camera.position_body_m - lidar_body)[:2])
                    chosen[level] = tracker.nearest(min(
                        offered, key=lambda item: np.linalg.norm(item.center_m - point[:2])))
                camera_ids[level].append(memories[level].target_id)
                track = tracker.tracks.get(chosen.get(level))
                label = "none"
                if track is not None and track.state == "visible":
                    local = rotation.T @ (track.center_m - origin)
                    errors = {name: np.linalg.norm(local - at) for name, at in truth.items()}
                    name = min(errors, key=errors.get)
                    label = name if errors[name] < 0.10 else "background"
                lidar_labels[level].append(label)
                if trace is not None:
                    trace.append((index, level, frame.img_bgr, dict(tracker.tracks)))
    initials = {"target": "T", "distractor": "D", "background": "b", "none": "."}
    rows = []
    for level in levels:
        ids, lidar = camera_ids[level], lidar_labels[level]
        window = lidar[timing["decoy_leaves"]:timing["target_leaves"]] if decoy else []
        rows.append({
            "seed": spec[0], "scene": spec[1], "drift": level,
            "max_yaw_error_deg": round(yaw_error[level], 2),
            "max_position_error_m": round(position_error[level], 4),
            "camera_outcome": _outcome(camera_labels[level], [i == ids[_SEED_FRAME] for i in ids]),
            "lidar_outcome": _outcome(lidar),
            "lidar_took_decoy": int("distractor" in window), **timing,
            "target_in_image": "".join("+" if count else "0" for count in in_image),
            "camera_labels": "".join(initials[x] for x in camera_labels[level]),
            "lidar_labels": "".join(initials[x] for x in lidar),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoy-scenes", type=int, default=40)
    parser.add_argument("--per-cell", type=int, default=10)
    parser.add_argument("--turning", type=int, default=80)
    parser.add_argument("--seed", type=int, default=5000, help="First seed of the drift scenes")
    parser.add_argument("--decoy-seed", type=int, default=70_000)
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1),
                        help="Parallel processes; each can need about 1 GB of memory")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    specs = [(args.decoy_seed + i, decoy) for decoy in DECOYS for i in range(args.decoy_scenes)]
    specs += _specs(args.per_cell, args.seed)
    specs += [(args.seed + 50_000 + i, "turning", False, -1) for i in range(args.turning)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = [row for scene in pool.map(run_scene, specs) for row in scene]

    groups = [(decoy, 0.0) for decoy in DECOYS if args.decoy_scenes]
    groups += [(kind, level) for kind in ("fixed", "walking", "turning") for level in DRIFT]
    print("Scenes ending on target / other prop / none, 1 cm LiDAR noise")
    for kind, level in groups:
        items = [r for r in rows if r["scene"] == kind and r["drift"] == level]
        if not items:
            continue
        texts = []
        for source in ("camera", "lidar"):
            counts = [sum(r[f"{source}_outcome"] == o for r in items)
                      for o in ("target", "distractor", "none")]
            low, high = _wilson(counts[0], len(items))
            texts.append(f"{source} {counts[0]}/{counts[1]}/{counts[2]} ({low:.0f}-{high:.0f}%)")
        extra = f"LiDAR took decoy {sum(r['lidar_took_decoy'] for r in items)}" if kind in DECOYS else (
            f"max yaw error median {np.median([r['max_yaw_error_deg'] for r in items]):.1f} deg, "
            f"position {100 * np.median([r['max_position_error_m'] for r in items]):.1f} cm")
        print(f"  {kind:10} drift {level:4.0%} n={len(items)} | {' | '.join(texts)} | {extra}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
