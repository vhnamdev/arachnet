"""Compare camera-only, LiDAR-only and shared memory on the same random scenes.

The simulator names the target once for these three. `auto` is the shared memory choosing
its own target by motion, so it is scored against whichever prop it chose first.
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
from nervous_system.optic_neuroplis.shape_tracks import ShapeTracks, scan_points, surface_features
from nervous_system.optic_neuroplis.shared_memory import SharedVisionMemory
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.vision_sensors import LIDAR_SITE_NAME, MuJoCoVisionSensors, RGBD_CAMERA_NAME

from .attention_identity import _attended_label, _body_labels, _labels
from .lidar_stress import _shared_scene, make_decoy_scene
from .lidar_tracking import _FRONT_M, _outcome
from .random_occlusion import (
    _HEIGHT, _PROP_Z_M, _SEED_FRAME, _VISIBLE_FRACTION, _WIDTH, _primary_vision, _specs, _wilson,
)


DECOYS = ("no_decoy", "other_color", "other_stripes", "narrow", "same_width")
SYSTEMS = ("camera", "lidar", "shared", "auto")
LIDAR_NOISE_M = 0.01


@torch.inference_mode()
def run_scene(spec, *, trace=None):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    decoy = spec[1] in DECOYS
    model, route, positions, timing = make_decoy_scene(*spec[:2]) if decoy else _shared_scene(spec)
    data = mujoco.MjData(model)
    bodies = {name: model.body(name).id for name in ("target", "distractor")}
    mocap = {name: model.body(name).mocapid[0] for name in positions}
    lidar_body = model.site(LIDAR_SITE_NAME).pos.copy()
    modules = _primary_vision(False), SecondaryVision().eval(), DepthEncoder(.05, 5)
    camera_memory = AttentionMemory()
    shared = SharedVisionMemory(lidar_body, range_noise_m=LIDAR_NOISE_M)
    auto = SharedVisionMemory(lidar_body, range_noise_m=LIDAR_NOISE_M, select_moving=True)
    pipelines = {
        "camera": VisualIntergration(*modules, attention_memory=camera_memory),
        "shared": VisualIntergration(*modules, shared_memory=shared),
        "auto": VisualIntergration(*modules, shared_memory=auto),
    }
    memories = {"camera": camera_memory, "shared": shared, "auto": auto}
    tracker, chosen = ShapeTracks(), None
    labels_by, ids = {name: [] for name in SYSTEMS}, {"camera": [], "shared": [], "auto": []}
    first_choice, first_id = None, None
    # Whether the memory's position of its own target is right, in or out of the image.
    held = []
    pixels, target_state = [], []
    rng = np.random.default_rng(100_000 + spec[0])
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
            ranges = frame.lidar_ranges_m + LIDAR_NOISE_M * rng.standard_normal(len(frame.lidar_ranges_m))
            labels = _body_labels(_labels(model, data, renderer), model)
            pixels.append(int(np.count_nonzero(labels == bodies["target"])))
            camera, view = frame.body_camera, frame.camera_view
            for name, pipeline in pipelines.items():
                result = pipeline.process(
                    frame.img_bgr, frame.depth_m, ranges, camera_view=view, body_camera=camera)
                labels_by[name].append(
                    _attended_label(result, labels, bodies["target"], bodies["distractor"]))

            body = view.world_from_camera @ camera.body_from_camera.T
            origin = (view.world_position_m + body @ (lidar_body - camera.position_body_m))[:2]
            features = surface_features(
                scan_points(ranges), body[:2, :2], origin, wraps=True, range_noise_m=LIDAR_NOISE_M)
            tracker.update(features, body[:2, :2], origin)
            truth = {name: positions[name][index] - (_FRONT_M, 0) for name in bodies}
            if index == _SEED_FRAME:
                # The simulator names the target once. Everything later uses sensor data.
                ys, xs = np.nonzero(labels == bodies["target"])
                nearest = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
                hint = (xs[nearest] / (_WIDTH - 1), ys[nearest] / (_HEIGHT - 1), 0.35)
                camera_memory.remember(frame.img_bgr, frame.depth_m, view, hint)
                shared.remember(frame.depth_m, hint)
                ray = np.linalg.solve(view.intrinsics, [xs[nearest], ys[nearest], 1.0])
                point = view.world_position_m + view.world_from_camera @ (
                    ray * frame.depth_m[ys[nearest], xs[nearest]])
                visible = {k: np.linalg.norm(t.center_m - point[:2])
                           for k, t in tracker.tracks.items() if t.state == "visible"}
                chosen = min(visible, key=visible.get, default=None)
            if first_id is None and auto.has_target:
                first_id = auto.target_id
                at = auto.objects[first_id].position_m
                errors = {name: np.linalg.norm(at - where) for name, where in truth.items()}
                nearest_prop = min(errors, key=errors.get)
                first_choice = nearest_prop if errors[nearest_prop] < 0.10 else "background"
            held.append(
                first_choice in truth and auto.target_id == first_id
                and np.linalg.norm(auto.objects[first_id].position_m - truth[first_choice]) < 0.10)
            for name, memory in memories.items():
                ids[name].append(memory.target_id)
            track, label = tracker.tracks.get(chosen), "none"
            if track is not None and track.state == "visible":
                errors = {name: np.linalg.norm(track.center_m - at) for name, at in truth.items()}
                name = min(errors, key=errors.get)
                label = name if errors[name] < 0.10 else "background"
            labels_by["lidar"].append(label)
            target_state.append(shared.objects[shared.target_id].state if shared.has_target else "none")
            if trace is not None:
                trace.append((index, shared, frame.img_bgr))
    pixels = np.array(pixels)
    seen = (np.arange(len(pixels)) > _SEED_FRAME) & (pixels > _VISIBLE_FRACTION * np.max(pixels))
    initials = {"target": "T", "distractor": "D", "background": "b", "none": "."}
    row = {"seed": spec[0], "scene": spec[1], "hold_bin": spec[3] if len(spec) > 3 else "", **timing,
           "frames_seen": int(seen.sum()), "target_in_image": "".join("+" if p else "0" for p in pixels),
           "shared_state": "".join(state[0] for state in target_state)}
    row["auto_first"] = first_choice or "none"
    row["auto_held"] = int(sum(held[-5:]) >= 3)
    if first_choice == "distractor":
        # Judge the chain against the prop it chose.
        swap = {"target": "distractor", "distractor": "target"}
        labels_by["auto"] = [swap.get(label, label) for label in labels_by["auto"]]
    for name in SYSTEMS:
        kept = None if name == "lidar" else [
            key == (first_id if name == "auto" else ids[name][_SEED_FRAME]) for key in ids[name]]
        label = np.array(labels_by[name])
        row[f"{name}_outcome"] = _outcome(labels_by[name], kept)
        row[f"{name}_correct_seen"] = int(np.count_nonzero((label == "target") & seen))
        row[f"{name}_wrong"] = int(np.count_nonzero(label[_SEED_FRAME + 1:] == "distractor"))
        row[f"{name}_labels"] = "".join(initials[x] for x in label)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cell", type=int, default=10)
    parser.add_argument("--turning", type=int, default=80)
    parser.add_argument("--decoy-scenes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--decoy-seed", type=int, default=80_000)
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1),
                        help="Parallel processes; each can need about 1 GB of memory")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    specs = _specs(args.per_cell, args.seed)
    specs += [(args.seed + 50_000 + i, "turning", False, -1) for i in range(args.turning)]
    specs += [(args.decoy_seed + i, decoy) for decoy in DECOYS for i in range(args.decoy_scenes)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(run_scene, specs))
    print("Scenes ending on target / other prop / none (95% CI), correct share of frames showing the target")
    for kind in ("fixed", "walking", "turning", *DECOYS):
        items = [r for r in rows if r["scene"] == kind]
        if not items:
            continue
        first = [r["auto_first"] for r in items]
        print(f"[{kind}] n={len(items)}, first choice target/other/background/none: "
              + "/".join(str(first.count(k)) for k in ("target", "distractor", "background", "none")))
        for name in SYSTEMS:
            counts = [sum(r[f"{name}_outcome"] == o for r in items) for o in ("target", "distractor", "none")]
            low, high = _wilson(counts[0], len(items))
            share = np.mean([r[f"{name}_correct_seen"] / r["frames_seen"] for r in items])
            wrong = sum(r[f"{name}_wrong"] > 0 for r in items)
            note = (f", position right at the end {sum(r['auto_held'] for r in items)}"
                    if name == "auto" else "")
            print(f"  {name:7} {counts[0]}/{counts[1]}/{counts[2]} ({low:.0f}-{high:.0f}%) "
                  f"frames {share:.0%}, scenes with any wrong frame {wrong}{note}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
