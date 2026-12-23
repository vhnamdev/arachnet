"""Measure target identity through occlusion with a similar-looking distractor."""

import argparse
from collections import Counter

import mujoco
import numpy as np
import torch

from nervous_system.optic_neuroplis.attention_memory import AttentionMemory
from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.primary_vision import PrimaryVision
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.vision_sensors import MuJoCoVisionSensors, RGBD_CAMERA_NAME

from .motion_occlusion import capture_route, scene_model


_WIDTH = 192
_HEIGHT = 128
_FRAME_PERIOD_S = 0.2
# Let the circuit see the target before the distractor moves in during occlusion.
_DISTRACTOR_Y_M = (1.25, 1.25, 1.25, 1.05, 0.72, 0.53, 0.51, 0.50)


def _long_crossing_path():
    """Use a fixed camera while the target reverses behind the nearer prop."""
    approach = zip((0.15, 0.18, 0.21, 0.24, 0.27, 0.30),
                   (0.56, 0.51, 0.46, 0.41, 0.36, 0.31))
    # The prop in front stays aligned in the image while the target changes direction.
    hidden = ((y, 0.78 / 0.93 * y) for y in (
        0.33, 0.35, 0.37, 0.39, 0.41, 0.40, 0.385, 0.37, 0.355, 0.34, 0.325,
    ))
    departure = zip((0.31, 0.29, 0.27, 0.25, 0.23, 0.21, 0.19, 0.17, 0.15),
                    (0.30, 0.34, 0.38, 0.42, 0.46, 0.50, 0.54, 0.58, 0.62))
    return [*approach, *hidden, *departure]


def _labels(model, data, renderer):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_camlight(model, data)
    renderer.update_scene(data, camera=RGBD_CAMERA_NAME)
    return renderer.render()


def _body_labels(labels, model):
    geom_ids, object_types = labels[..., 0], labels[..., 1]
    valid = (object_types == mujoco.mjtObj.mjOBJ_GEOM) & (geom_ids >= 0)
    body_ids = np.full(geom_ids.shape, -1, dtype=np.int32)
    body_ids[valid] = model.geom_bodyid[geom_ids[valid]]
    return body_ids


def _attended_label(result, labels, target_id, distractor_id):
    rgb = result["rgb"]
    if rgb["attention_source"] == "laplacian":
        return "none"
    focus = rgb["fovea_info"]
    y = round(focus["cy"] * (labels.shape[0] - 1))
    x = round(focus["cx"] * (labels.shape[1] - 1))
    if labels[y, x] == target_id:
        return "target"
    if labels[y, x] == distractor_id:
        return "distractor"
    return "background"


@torch.inference_mode()
def run_identity_trial(*, textured=False, crossing=False, long_occlusion=False, id_trace=None):
    crossing = crossing or long_occlusion
    textured = textured or crossing
    model = scene_model(
        include_occluder=not crossing, include_distractor=True,
        textured=textured, identical_stripes=crossing,
    )
    reference_model = scene_model(include_occluder=False, textured=textured)
    data = mujoco.MjData(model)
    reference = mujoco.MjData(reference_model)
    target_id = model.body("target").id
    distractor_id = model.body("distractor").id
    reference_id = reference_model.body("target").id
    primary, lidar, depth = PrimaryVision().eval(), SecondaryVision().eval(), DepthEncoder(.05, 5)
    modes = [
        VisualIntergration(primary, lidar, depth),
        VisualIntergration(
            primary, lidar, depth,
            attention_memory=AttentionMemory(use_motion_prior=False, use_texture=False, use_object_ids=False),
        ),
        VisualIntergration(
            primary, lidar, depth,
            attention_memory=AttentionMemory(use_texture=False, use_object_ids=False),
        ),
        VisualIntergration(
            primary, lidar, depth,
            attention_memory=AttentionMemory(
                use_motion_prior=False, use_texture_reacquisition=False, use_object_ids=False,
            ),
        ),
        VisualIntergration(
            primary, lidar, depth,
            attention_memory=AttentionMemory(use_texture_reacquisition=False, use_object_ids=False),
        ),
        VisualIntergration(primary, lidar, depth, attention_memory=AttentionMemory(use_object_ids=False)),
    ]
    if long_occlusion:
        modes = [
            VisualIntergration(
                primary, lidar, depth, attention_memory=AttentionMemory(keep_occluded_id=False)
            ),
            VisualIntergration(primary, lidar, depth, attention_memory=AttentionMemory()),
        ]
    elif crossing:
        modes = [modes[-1], VisualIntergration(primary, lidar, depth, attention_memory=AttentionMemory())]

    path = _long_crossing_path() if long_occlusion else None
    route = capture_route(model)
    if path is not None:
        route = [route[0]] * len(path)
    results = []
    with (
        MuJoCoVisionSensors(model, width=_WIDTH, height=_HEIGHT) as sensors,
        mujoco.Renderer(model, width=_WIDTH, height=_HEIGHT) as label_renderer,
        mujoco.Renderer(reference_model, width=_WIDTH, height=_HEIGHT) as reference_renderer,
    ):
        label_renderer.enable_segmentation_rendering()
        reference_renderer.enable_segmentation_rendering()
        for frame_index, qpos in enumerate(route):
            data.qpos[:] = reference.qpos[:] = qpos
            if crossing:
                # Parallel paths in opposite directions, at different camera depths.
                # The nearer prop occludes the farther target at their image crossing.
                target_y, distractor_y = (
                    (0.12 + 0.023 * frame_index, 0.60 - 0.024 * frame_index)
                    if path is None else path[frame_index]
                )
                data.mocap_pos[0] = reference.mocap_pos[0] = (1.16, target_y, 0.23)
                data.mocap_pos[1] = (1.01, distractor_y, 0.23)
            else:
                target_y = 0.34 + 0.18 * np.sin(frame_index * 0.65)
                data.mocap_pos[0, 1] = reference.mocap_pos[0, 1] = target_y
                data.mocap_pos[1, 1] = _DISTRACTOR_Y_M[min(frame_index, len(_DISTRACTOR_Y_M) - 1)]
            data.time = frame_index * _FRAME_PERIOD_S
            frame = sensors.capture(data)

            # These label images are reserved for scoring and never enter the attention loop.
            labels = _body_labels(_labels(model, data, label_renderer), model)
            unobstructed = _body_labels(
                _labels(reference_model, reference, reference_renderer), reference_model
            )
            visible = np.count_nonzero(labels == target_id)
            full = np.count_nonzero(unobstructed == reference_id)
            distractor_visible = np.count_nonzero(labels == distractor_id)
            attended = []
            for pipeline in modes:
                result = pipeline.process(
                    frame.img_bgr, frame.depth_m, frame.lidar_ranges_m, camera_view=frame.camera_view
                )
                attended.append(_attended_label(result, labels, target_id, distractor_id))
            if textured and frame_index == 2:
                # Give all trackers the same initial target in the appearance comparison.
                # Subsequent frames use sensor data alone to maintain the track.
                ys, xs = np.nonzero(labels == target_id)
                assert xs.size > 0
                nearest = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2)
                hint = (float(xs[nearest] / (_WIDTH - 1)), float(ys[nearest] / (_HEIGHT - 1)), 0.35)
                for pipeline in modes:
                    if pipeline.attention_memory is not None:
                        pipeline.attention_memory.remember(
                            frame.img_bgr, frame.depth_m, frame.camera_view, hint
                        )
            results.append((visible, full, distractor_visible, tuple(attended)))
            if id_trace is not None and crossing:
                memory = modes[-1].attention_memory
                id_trace.append((memory.target_id, memory.object_states))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument("--textured", action="store_true", help="Add differently oriented stripes")
    scene.add_argument("--crossing", action="store_true", help="Cross two props with identical stripes")
    scene.add_argument("--long-occlusion", action="store_true", help="Reverse while fully occluded")
    args = parser.parse_args()
    torch.set_num_threads(2)
    id_trace = []
    crossing = args.crossing or args.long_occlusion
    frames = run_identity_trial(
        textured=args.textured, crossing=crossing, long_occlusion=args.long_occlusion, id_trace=id_trace,
    )
    if args.textured or crossing:
        print("Appearance comparison: all trackers seeded from the same target in frame 2.")
    else:
        assert all(label == "target" for label in frames[2][3])
    assert any(visible == 0 and full > 0 and distractor_pixels > 0
               for visible, full, distractor_pixels, _ in frames)
    if args.long_occlusion:
        modes = ("previous ID memory", "+ depth-supported hold")
    elif crossing:
        modes = ("previous memory", "+ persistent IDs")
    else:
        modes = ("memory off", "color+depth", "+ trajectory", "+ texture", "previous full", "+ reacquisition")
    print("frame | target visible/full | distractor pixels | " + " | ".join(modes))
    for index, (visible, full, distractor_visible, labels) in enumerate(frames):
        print(index, f"{visible}/{full}", distractor_visible, *labels, sep=" | ")
    start = 3 if args.textured or crossing else 1
    for mode, kind in enumerate(modes):
        counts = Counter(labels[mode] for _, _, _, labels in frames[start:])
        wrong_object = [
            i for i, (_, _, _, labels) in enumerate(frames[start:], start)
            if labels[mode] == "distractor"
        ]
        print(kind, dict(counts), "distractor frames:", wrong_object)
    if args.crossing:
        target_id = id_trace[10][0]
        assert target_id is not None and id_trace[11][0] == id_trace[13][0] == target_id
        assert id_trace[11][1][target_id] == "occluded"
        assert id_trace[13][1][target_id] == "visible"
        assert any(key != target_id and state == "visible" for key, state in id_trace[11][1].items())
        for index in (10, 11, 12, 13):
            print(f"Frame {index} target ID and track states: {id_trace[index]}")
    if args.long_occlusion:
        hidden = [i for i, (visible, full, _, _) in enumerate(frames) if visible == 0 and full > 0]
        assert hidden == list(range(6, 17))
        initial_id = id_trace[2][0]
        assert initial_id is not None
        first_released = next(
            (index for index in hidden if id_trace[index][0] != initial_id), None
        )
        after_hidden = [
            (index, labels[1], id_trace[index][0])
            for index, (_, _, _, labels) in enumerate(frames) if index > hidden[-1]
        ]
        print("Fully occluded frames:", hidden)
        print("Initial target ID:", initial_id, "first frame without that ID:", first_released)
        print("After occlusion (frame, selected object, track ID):", after_hidden)
        first_recovered = next(
            (index for index, label, track_id in after_hidden if label == "target" and track_id == initial_id),
            None,
        )
        print("First read of original target and ID after occlusion:", first_recovered)


if __name__ == "__main__":
    main()
