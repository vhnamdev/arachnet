"""Test LiDAR tracking seeded by the camera through features both sensors share.

The covered scenes reuse the seeds of random_occlusion. In the turning scenes the
robot rotates until both props leave the camera image, then rotates back.
"""

import argparse
import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from nervous_system.optic_neuroplis.attention_memory import AttentionMemory
from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.shape_tracks import (
    ShapeTracks, depth_points, scan_points, surface_features,
)
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.octopod import OctopodSimulation
from simulation.vision_sensors import LIDAR_SITE_NAME, MuJoCoVisionSensors, RGBD_CAMERA_NAME

from .attention_identity import _attended_label, _body_labels, _labels
from .random_occlusion import (
    _HEIGHT, _PROP_Z_M, _SEED_FRAME, _WIDTH, Scene, _models, _primary_vision, _specs, _wilson,
    make_scene,
)


NOISE_M = (0.0, 0.01, 0.02)
_FRONT_M = 0.06


def make_turning_scene(model, seed):
    """Two props move side to side while the robot looks away and back."""
    rng = np.random.default_rng(seed)
    sim = OctopodSimulation(model=model)
    for _ in range(250):
        sim.step("stop")
    away = int(rng.integers(5, 31))
    swing = int(rng.integers(6, 11))
    angle = rng.choice((-1, 1)) * rng.uniform(math.radians(100), math.radians(170))
    turn = np.concatenate((
        np.zeros(6), np.linspace(0, angle, swing + 1)[1:], np.full(away, angle),
        np.linspace(angle, 0, swing + 1)[1:], np.zeros(8),
    ))
    frames = len(turn)
    qpos = np.repeat(sim.data.qpos[None], frames, axis=0)
    w, x, y, z = qpos[0, 3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) + turn
    qpos[:, 3:7] = np.column_stack((np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)))
    target_x, gap = 0.17 + rng.uniform(0.85, 1.15), rng.uniform(0.14, 0.22)

    def path(start):
        amplitude, period = rng.uniform(0.05, 0.20), rng.uniform(25, 60)
        phase = rng.uniform(0, 2 * math.pi)
        wave = np.sin(2 * math.pi * np.arange(frames) / period + phase)
        return start + amplitude * (wave - wave[_SEED_FRAME])

    side = rng.choice((-1, 1))
    return Scene(seed, "turning", False, -1, away, 0.0, False, target_x, gap, qpos,
                 path(-side * 0.18), path(side * 0.18))


def _outcome(labels, kept_id=None):
    """Judge the last five frames. The target only counts while it keeps its first ID."""
    kept = [True] * len(labels) if kept_id is None else kept_id
    end = [name if name != "target" or same else "none" for name, same in zip(labels, kept)][-5:]
    return next((name for name in ("target", "distractor") if end.count(name) >= 3), "none")


@torch.inference_mode()
def run_scene(spec):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    model, _ = _models()
    scene = make_turning_scene(model, spec[0]) if spec[1] == "turning" else make_scene(model, *spec)
    data = mujoco.MjData(model)
    bodies = {"target": model.body("target").id, "distractor": model.body("distractor").id}
    lidar_body = model.site(LIDAR_SITE_NAME).pos.copy()
    memory = AttentionMemory()
    pipeline = VisualIntergration(
        _primary_vision(False), SecondaryVision().eval(), DepthEncoder(.05, 5), attention_memory=memory
    )
    trackers = {noise: ShapeTracks() for noise in NOISE_M}
    chosen = {noise: None for noise in NOISE_M}
    rng = np.random.default_rng(100_000 + scene.seed)
    camera_ids = []
    camera_labels, lidar_labels = [], {noise: [] for noise in NOISE_M}
    agreement, speeds, visible_counts = [], {noise: [] for noise in NOISE_M}, []
    with (
        MuJoCoVisionSensors(model, width=_WIDTH, height=_HEIGHT) as sensors,
        mujoco.Renderer(model, width=_WIDTH, height=_HEIGHT) as renderer,
    ):
        renderer.enable_segmentation_rendering()
        for index, qpos in enumerate(scene.qpos):
            data.qpos[:] = qpos
            data.mocap_pos[0] = (scene.target_x_m, scene.target_y_m[index], _PROP_Z_M)
            data.mocap_pos[1] = (
                scene.target_x_m - scene.depth_gap_m, scene.distractor_y_m[index], _PROP_Z_M)
            frame = sensors.capture(data)
            labels = _body_labels(_labels(model, data, renderer), model)
            visible_counts.append(int(np.count_nonzero(labels == bodies["target"])))
            result = pipeline.process(
                frame.img_bgr, frame.depth_m, frame.lidar_ranges_m, camera_view=frame.camera_view)
            camera_labels.append(
                _attended_label(result, labels, bodies["target"], bodies["distractor"]))

            # Recover the planar LiDAR pose from the camera pose and its body calibration.
            camera, view = frame.body_camera, frame.camera_view
            body_rotation = view.world_from_camera @ camera.body_from_camera.T
            origin = view.world_position_m + body_rotation @ (lidar_body - camera.position_body_m)
            rotation, origin = body_rotation[:2, :2], origin[:2]
            truth = {
                "target": np.array([scene.target_x_m - _FRONT_M, scene.target_y_m[index]]),
                "distractor": np.array([
                    scene.target_x_m - scene.depth_gap_m - _FRONT_M, scene.distractor_y_m[index]]),
            }
            camera_features = surface_features(
                depth_points(frame.depth_m, camera.intrinsics, camera.body_from_camera,
                             camera.position_body_m, lidar_body),
                rotation, origin, viewpoint=(camera.position_body_m - lidar_body)[:2],
            )
            seeded = None
            if index == _SEED_FRAME:
                # The simulator names the target once, as in the camera experiment.
                ys, xs = np.nonzero(labels == bodies["target"])
                nearest = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
                memory.remember(
                    frame.img_bgr, frame.depth_m, frame.camera_view,
                    (xs[nearest] / (_WIDTH - 1), ys[nearest] / (_HEIGHT - 1), 0.35))
                pixel = np.linalg.solve(
                    camera.intrinsics, [xs[nearest], ys[nearest], 1.0]
                ) * frame.depth_m[ys[nearest], xs[nearest]]
                point = view.world_position_m + view.world_from_camera @ pixel
                seeded = min(camera_features,
                             key=lambda item: np.linalg.norm(item.center_m - point[:2]))
            camera_ids.append(memory.target_id)
            for noise, tracker in trackers.items():
                ranges = frame.lidar_ranges_m + noise * rng.standard_normal(len(frame.lidar_ranges_m))
                features = surface_features(scan_points(ranges), rotation, origin, wraps=True,
                                            range_noise_m=noise)
                tracker.update(features, rotation, origin)
                if seeded is not None:
                    chosen[noise] = tracker.nearest(seeded)
                track = tracker.tracks.get(chosen[noise])
                label = "none"
                if track is not None and track.state == "visible":
                    errors = {name: np.linalg.norm(track.center_m - at) for name, at in truth.items()}
                    name = min(errors, key=errors.get)
                    label = name if errors[name] < 0.10 else "background"
                    if label == "target" and len(track.history) == 6:
                        true_velocity = (scene.target_y_m[index] - scene.target_y_m[index - 5]) / 5
                        speeds[noise].append((track.velocity_m_per_frame[1], true_velocity))
                lidar_labels[noise].append(label)
                for name, at in truth.items():
                    pair = [min(items, key=lambda f: np.linalg.norm(f.center_m - at), default=None)
                            for items in (camera_features, features)]
                    if all(f is not None and f.complete and np.linalg.norm(f.center_m - at) < 0.10
                           for f in pair):
                        agreement.append((
                            noise, float(np.linalg.norm(pair[0].center_m - pair[1].center_m)),
                            abs(pair[0].width_m - pair[1].width_m)))
    initials = {"target": "T", "distractor": "D", "background": "b", "none": "."}
    row = {
        "seed": scene.seed, "scene": spec[1], "hold_bin": spec[3], "hold_frames": scene.hold_frames,
        "camera_outcome": _outcome(
            camera_labels, [key == camera_ids[_SEED_FRAME] for key in camera_ids]),
        "camera_labels": "".join(initials[x] for x in camera_labels),
        "target_in_image": "".join("+" if count else "0" for count in visible_counts),
    }
    for noise in NOISE_M:
        name = f"lidar_{round(noise * 1000)}mm"
        row[f"{name}_outcome"] = _outcome(lidar_labels[noise])
        row[f"{name}_labels"] = "".join(initials[x] for x in lidar_labels[noise])
    return row, agreement, speeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cell", type=int, default=10)
    parser.add_argument("--turning", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1),
                        help="Parallel processes; each can need about 1 GB of memory")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    specs = _specs(args.per_cell, args.seed)
    specs += [(args.seed + 50_000 + i, "turning", False, -1) for i in range(args.turning)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(run_scene, specs))
    rows = [row for row, _, _ in results]
    agreement = np.array([item for _, items, _ in results for item in items])
    print("Camera and LiDAR features of the same uncut surface")
    for noise in NOISE_M:
        part = agreement[agreement[:, 0] == noise]
        pairs = np.array([p for _, _, s in results for p in s[noise]])
        error = np.abs(pairs[:, 0] - pairs[:, 1])
        print(f"  noise {noise * 100:.0f} cm: n={len(part)}, center gap median {100 * np.median(part[:, 1]):.1f} "
              f"cm, 95th {100 * np.quantile(part[:, 1], .95):.1f}; width gap median "
              f"{100 * np.median(part[:, 2]):.1f} cm, 95th {100 * np.quantile(part[:, 2], .95):.1f}; "
              f"lateral speed error median {100 * np.median(error):.2f} cm/frame "
              f"(true speed median {100 * np.median(np.abs(pairs[:, 1])):.2f})")
    groups = [("covered, all", lambda r: r["scene"] != "turning")]
    groups += [(f"covered, bin {b}", lambda r, b=b: r["hold_bin"] == b) for b in range(4)]
    groups += [("walking", lambda r: r["scene"] == "walking"), ("turning away", lambda r: r["scene"] == "turning")]
    sources = ["camera"] + [f"lidar_{round(noise * 1000)}mm" for noise in NOISE_M]
    for title, keep in groups:
        items = [r for r in rows if keep(r)]
        if not items:
            continue
        print(f"[{title}] {len(items)} scenes, ended target / distractor / none")
        for source in sources:
            outcomes = [r[f"{source}_outcome"] for r in items]
            counts = [outcomes.count(name) for name in ("target", "distractor", "none")]
            low, high = _wilson(counts[0], len(items))
            print(f"  {source:11} {counts[0]}/{counts[1]}/{counts[2]}  95% CI {low:.0f}-{high:.0f}%")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
