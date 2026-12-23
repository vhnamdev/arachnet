"""Measure ID retention over seeded random occlusions between two identical props.

Every memory version receives the same frames. Scene parameters depend only on the
seed, and scenes are rejected on geometry alone, before any tracker runs.
"""

import argparse
import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from multiprocessing import get_context
from pathlib import Path

import cv2
import mujoco
import numpy as np
import torch

from nervous_system.optic_neuroplis.attention_memory import AttentionMemory
from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.primary_vision import PrimaryVision
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.octopod import OctopodSimulation
from simulation.vision_sensors import MuJoCoVisionSensors, RGBD_CAMERA_NAME

from .attention_identity import _attended_label, _body_labels, _labels
from .motion_occlusion import scene_model


_WIDTH, _HEIGHT = 192, 128
_FRAME_PERIOD_S = 0.2
_PROP_Z_M = 0.23
_SEED_FRAME = 2
_TAIL_FRAMES = 12
_VISIBLE_FRACTION = 0.15
# Planned number of frames with the props aligned, inclusive.
HOLD_BINS = ((1, 5), (6, 11), (12, 16), (17, 24))
CAMERAS = ("fixed", "walking")
VERSIONS = {
    "no_id": dict(use_object_ids=False),
    "id": dict(keep_occluded_id=False),
    "id_hold": dict(),
}


@dataclass(frozen=True)
class Scene:
    seed: int
    camera: str
    reverses: bool
    hold_bin: int
    hold_frames: int
    target_speed_m: float
    passes_through: bool
    target_x_m: float
    depth_gap_m: float
    qpos: np.ndarray
    target_y_m: np.ndarray
    distractor_y_m: np.ndarray


class _BlendedGait:
    """Scale the walking gait toward standing and add a constant turn."""

    def __init__(self, trajectory, forward, turn):
        self.trajectory, self.forward, self.turn = trajectory, forward, turn

    def sample(self, phases, *, action="forward"):
        walk, stance = self.trajectory.sample(phases, action=action)
        if action != "forward":
            return walk, stance
        side = "turn_left" if self.turn > 0 else "turn_right"
        turning, _ = self.trajectory.sample(phases, action=side)
        standing, _ = self.trajectory.sample(phases, action="stop")
        rest = 1.0 - self.forward - abs(self.turn)
        return self.forward * walk + abs(self.turn) * turning + rest * standing, stance


def _models():
    model = scene_model(
        include_occluder=False, include_distractor=True, textured=True, identical_stripes=True
    )
    reference = scene_model(include_occluder=False, textured=True)
    for item in (model, reference):
        # Keep background props clear of the paths of the two tracked props.
        item.geom("mid_block").pos[:] = (1.95, -0.60, 0.21)
        item.geom("far_block").pos[:] = (1.95, 0.70, 0.24)
    return model, reference


def _camera_route(model, camera, frames, rng):
    """Return robot poses and the matching camera positions and headings."""
    sim = OctopodSimulation(model=model)
    if camera == "walking":
        forward, turn = rng.uniform(0.15, 0.50), rng.uniform(-0.15, 0.15)
        sim.controller.trajectory = _BlendedGait(sim.controller.trajectory, forward, turn)
    for _ in range(250):
        sim.step("stop")
    sim.controller.cpg.reset()
    camera_id = model.camera(RGBD_CAMERA_NAME).id
    qpos, positions, headings = [], [], []
    for frame in range(frames):
        if frame and camera == "walking":
            for _ in range(round(_FRAME_PERIOD_S / sim.dt)):
                sim.step("forward")
        qpos.append(sim.data.qpos.copy())
        pose = mujoco.MjData(model)
        pose.qpos[:] = sim.data.qpos
        mujoco.mj_kinematics(model, pose)
        mujoco.mj_camlight(model, pose)
        positions.append(pose.cam_xpos[camera_id].copy())
        look = -pose.cam_xmat[camera_id].reshape(3, 3)[:, 2]
        headings.append(math.atan2(look[1], look[0]))
    assert all(warning.number == 0 for warning in sim.data.warning)
    return np.array(qpos), np.array(positions), np.array(headings)


def make_scene(model, seed, camera, reverses, hold_bin) -> Scene:
    rng = np.random.default_rng(seed)
    for _ in range(200):
        hold = int(rng.integers(HOLD_BINS[hold_bin][0], HOLD_BINS[hold_bin][1] + 1))
        relative_speed = rng.uniform(0.03, 0.06)
        start_offset = rng.uniform(0.30, 0.40)
        approach = math.ceil(start_offset / relative_speed)
        frames = approach + hold + _TAIL_FRAMES
        side = rng.choice((-1, 1))
        passes = bool(rng.integers(2))
        after = np.arange(1, _TAIL_FRAMES + 1) * relative_speed
        # Lateral gap between the props, measured in the target's depth plane.
        offset = side * np.concatenate((
            np.arange(approach, 0, -1) * relative_speed, np.zeros(hold),
            np.minimum(after, 0.45) * (-1 if passes else 1),
        ))

        # Long paths need lower speeds to stay inside the field of view.
        speed = rng.uniform(0.006, min(0.03, (1.3 if reverses else 0.8) / frames))
        steps = np.full(frames, speed * rng.choice((-1, 1)))
        steps[0] = 0.0
        if reverses:
            steps[approach + int(rng.integers(hold)) + 1:] *= -1
        target_y = np.cumsum(steps)

        qpos, position, heading = _camera_route(model, camera, frames, rng)
        target_x = position[:, 0].max() + rng.uniform(0.85, 1.15)
        gap = rng.uniform(0.14, 0.22)
        center_line = position[:, 1] + np.tan(heading) * (target_x - position[:, 0])
        target_y += center_line.mean() - (target_y.max() + target_y.min()) / 2

        bearing = np.arctan2(target_y - position[:, 1], target_x - position[:, 0]) - heading
        if np.max(np.abs(bearing)) > math.radians(30):
            continue
        fraction = (target_x - gap - position[:, 0]) / (target_x - position[:, 0])
        distractor_y = position[:, 1] + fraction * (target_y + offset - position[:, 1])
        return Scene(seed, camera, reverses, hold_bin, hold, speed, passes, target_x, gap,
                     qpos, target_y, distractor_y)
    raise RuntimeError(f"No valid geometry for seed {seed}")


class _ConstantFeatures(torch.nn.Module):
    """Stand in for an image encoder whose output attention never reads."""

    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, image):
        return image.new_zeros((image.shape[0], self.size))


@cache
def _primary_vision(full_encoder):
    primary = PrimaryVision().eval()
    if not full_encoder:
        # Gaze and memory use pixels and depth. Skipping the embeddings keeps them unchanged.
        primary.fovea_encoder = _ConstantFeatures(768)
        primary.periph_encoder = _ConstantFeatures(128)
    return primary


def _longest_run(flags):
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


@torch.inference_mode()
def run_scene(spec, *, full_encoder=False, trace=None):
    # Scenes already run in parallel processes.
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    model, reference_model = _models()
    scene = make_scene(model, *spec)
    data, reference = mujoco.MjData(model), mujoco.MjData(reference_model)
    target_id, distractor_id = model.body("target").id, model.body("distractor").id
    reference_id = reference_model.body("target").id
    primary = _primary_vision(full_encoder)
    lidar, depth = SecondaryVision().eval(), DepthEncoder(.05, 5)
    pipelines = {
        name: VisualIntergration(primary, lidar, depth, attention_memory=AttentionMemory(**options))
        for name, options in VERSIONS.items()
    }
    visible, full = [], []
    labels_by, ids_by = {k: [] for k in VERSIONS}, {k: [] for k in VERSIONS}
    with (
        MuJoCoVisionSensors(model, width=_WIDTH, height=_HEIGHT) as sensors,
        mujoco.Renderer(model, width=_WIDTH, height=_HEIGHT) as label_renderer,
        mujoco.Renderer(reference_model, width=_WIDTH, height=_HEIGHT) as reference_renderer,
    ):
        label_renderer.enable_segmentation_rendering()
        reference_renderer.enable_segmentation_rendering()
        for index, qpos in enumerate(scene.qpos):
            data.qpos[:] = reference.qpos[:] = qpos
            data.mocap_pos[0] = reference.mocap_pos[0] = (
                scene.target_x_m, scene.target_y_m[index], _PROP_Z_M)
            data.mocap_pos[1] = (
                scene.target_x_m - scene.depth_gap_m, scene.distractor_y_m[index], _PROP_Z_M)
            data.time = index * _FRAME_PERIOD_S
            frame = sensors.capture(data)
            # Simulator labels are used to seed the target once and to score.
            labels = _body_labels(_labels(model, data, label_renderer), model)
            clear = _body_labels(
                _labels(reference_model, reference, reference_renderer), reference_model)
            visible.append(int(np.count_nonzero(labels == target_id)))
            full.append(int(np.count_nonzero(clear == reference_id)))
            for name, pipeline in pipelines.items():
                result = pipeline.process(
                    frame.img_bgr, frame.depth_m, frame.lidar_ranges_m,
                    camera_view=frame.camera_view,
                )
                labels_by[name].append(_attended_label(result, labels, target_id, distractor_id))
                if index == _SEED_FRAME:
                    ys, xs = np.nonzero(labels == target_id)
                    nearest = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
                    pipeline.attention_memory.remember(
                        frame.img_bgr, frame.depth_m, frame.camera_view,
                        (xs[nearest] / (_WIDTH - 1), ys[nearest] / (_HEIGHT - 1), 0.35),
                    )
                ids_by[name].append(pipeline.attention_memory.target_id)
            if trace is not None:
                trace.append((frame.img_bgr, dict(pipelines["id_hold"].attention_memory.object_states)))

    visible, full = np.array(visible), np.array(full)
    hidden = visible == 0
    scored = np.arange(len(full)) > _SEED_FRAME
    seen = scored & (visible > _VISIBLE_FRACTION * full)
    last_hidden = int(np.flatnonzero(hidden).max()) if hidden.any() else -1
    # First frame after the occlusion with enough of the target in view to judge.
    back = np.flatnonzero(seen & (np.arange(len(full)) > last_hidden))
    rows = []
    for name in VERSIONS:
        label, ids = np.array(labels_by[name]), ids_by[name]
        after = np.arange(len(full)) > last_hidden
        same_id = np.array([name == "no_id" or i == ids[_SEED_FRAME] for i in ids])
        on_target = (label == "target") & after & same_id
        recovered = np.flatnonzero(on_target)
        # Judge the outcome over the last five frames, when the target is clear again.
        end = label[-5:]
        if np.count_nonzero(on_target[-5:]) >= 3:
            outcome = "correct"
        elif np.count_nonzero(end == "distractor") >= 3:
            outcome = "wrong"
        else:
            outcome = "none"
        rows.append({
            "seed": scene.seed, "version": name, "camera": scene.camera,
            "reverses": int(scene.reverses), "hold_bin": scene.hold_bin,
            "hold_frames": scene.hold_frames, "hidden_frames": _longest_run(hidden),
            "target_speed_m_per_frame": round(scene.target_speed_m, 4),
            "passes_through": int(scene.passes_through),
            "target_x_m": round(scene.target_x_m, 3), "depth_gap_m": round(scene.depth_gap_m, 3),
            "frames_scored": int(scored.sum()), "frames_seen": int(seen.sum()),
            "correct": int(np.count_nonzero((label == "target") & scored)),
            "correct_seen": int(np.count_nonzero((label == "target") & seen)),
            "wrong": int(np.count_nonzero((label == "distractor") & scored)),
            "background": int(np.count_nonzero((label == "background") & scored)),
            "none": int(np.count_nonzero((label == "none") & scored)),
            "outcome": outcome,
            "recovery_delay_frames": (
                max(0, int(recovered[0] - back[0])) if recovered.size and back.size else ""),
            "min_full_pixels": int(full.min()),
            "labels": "".join({"target": "T", "distractor": "D", "background": "b", "none": "."}[x]
                              for x in label),
            "seed_id_alive": "" if name == "no_id" else "".join(
                "-" if k < _SEED_FRAME else "01"[int(v)] for k, v in enumerate(same_id)),
            "visible": "".join("0" if h else ("+" if s else "-")
                               for h, s in zip(hidden, visible > _VISIBLE_FRACTION * full)),
        })
    return rows


def _specs(per_cell, base_seed):
    cells = [(c, r, b) for c in CAMERAS for r in (False, True) for b in range(len(HOLD_BINS))]
    return [(base_seed + i, *cell)
            for i, cell in enumerate(cell for cell in cells for _ in range(per_cell))]


def _wilson(successes, count):
    if not count:
        return 0.0, 0.0
    z, p = 1.96, successes / count
    middle = (p + z * z / (2 * count)) / (1 + z * z / count)
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return 100 * (middle - half), 100 * (middle + half)


def report(rows):
    def percent(items, numerator, denominator):
        values = np.array([100 * r[numerator] / r[denominator] for r in items if r[denominator]])
        return f"{values.mean():5.1f} ± {values.std(ddof=1):4.1f}"

    print("Per-scene mean ± SD (%):")
    print("version  | correct/visible | correct/all | wrong/all | none/all | "
          "ended correct / wrong / none | 95% CI of ended correct")
    groups = [("all", lambda r: True)]
    groups += [(f"camera={c}", lambda r, c=c: r["camera"] == c) for c in CAMERAS]
    groups += [(f"reverses={v}", lambda r, v=v: r["reverses"] == v) for v in (0, 1)]
    groups += [(f"passes_through={v}", lambda r, v=v: r["passes_through"] == v) for v in (0, 1)]
    groups += [(f"hold {low}-{high} frames", lambda r, b=b: r["hold_bin"] == b)
               for b, (low, high) in enumerate(HOLD_BINS)]
    for title, keep in groups:
        print(f"[{title}]")
        for version in VERSIONS:
            items = [r for r in rows if r["version"] == version and keep(r)]
            counts = [sum(r["outcome"] == o for r in items) for o in ("correct", "wrong", "none")]
            low, high = _wilson(counts[0], len(items))
            print(f"{version:8} | {percent(items, 'correct_seen', 'frames_seen')} | "
                  f"{percent(items, 'correct', 'frames_scored')} | "
                  f"{percent(items, 'wrong', 'frames_scored')} | "
                  f"{percent(items, 'none', 'frames_scored')} | "
                  f"{counts[0]}/{counts[1]}/{counts[2]} of {len(items)} | {low:.0f}-{high:.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cell", type=int, default=10,
                        help="Scenes for each camera, reversal and occlusion-length combination")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1),
                        help="Parallel processes; each can need about 1 GB of memory")
    parser.add_argument("--full-encoder", action="store_true",
                        help="Also compute image embeddings, which do not affect tracking")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    specs = _specs(args.per_cell, args.seed)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        rows = [row for scene in pool.map(partial(run_scene, full_encoder=args.full_encoder), specs) for row in scene]
    print(f"{len(specs)} scenes, seeds {specs[0][0]}-{specs[-1][0]}")
    report(rows)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
