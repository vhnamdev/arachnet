"""Evaluate motion compensation or attention memory on one curved gait."""

import argparse
import math
from xml.etree.ElementTree import SubElement, fromstring, tostring

import mujoco
import numpy as np
import torch

from nervous_system.optic_neuroplis.attention_memory import AttentionMemory
from nervous_system.optic_neuroplis.depth_encoder import DepthEncoder
from nervous_system.optic_neuroplis.motion_detector import MotionDetector
from nervous_system.optic_neuroplis.primary_vision import PrimaryVision
from nervous_system.optic_neuroplis.secondary_vision import SecondaryVision
from nervous_system.optic_neuroplis.visual_integration import VisualIntergration
from simulation.octopod import OctopodSimulation, _model_xml
from simulation.vision_sensors import MuJoCoVisionSensors


def scene_model(
    include_occluder=True, *, include_distractor=False, textured=False, identical_stripes=False
):
    root = fromstring(_model_xml("flat"))
    world = root.find("worldbody")
    for name, pos, size, rgba in (
        ("near_post", ".60 .17 .25", ".045 .05 .25", ".10 .45 .8 1"),
        ("mid_block", "1.23 -.27 .21", ".10 .09 .21", ".1 .68 .2 1"),
        ("far_block", "1.73 .55 .24", ".10 .14 .24", ".8 .70 .18 1"),
        ("backdrop", "2.35 0 .36", ".05 1.45 .50", ".23 .27 .31 1"),
    ):
        if include_occluder or name != "near_post":
            SubElement(world, "geom", name=name, type="box", pos=pos, size=size, rgba=rgba,
                       contype="0", conaffinity="0")
    # Visual props leave the gait trajectory unchanged in both scenes.
    target = SubElement(world, "body", name="target", mocap="true", pos="1.06 .34 .23")
    SubElement(target, "geom", name="red_target", type="box", size=".06 .075 .09",
               rgba="1 .22 .08 1", contype="0", conaffinity="0")
    if textured:
        _add_stripes(target, vertical=True)
    if include_distractor:
        distractor = SubElement(world, "body", name="distractor", mocap="true", pos="1.095 .90 .23")
        SubElement(distractor, "geom", name="red_distractor", type="box", size=".06 .075 .09",
                   rgba="1 .22 .08 1" if identical_stripes else ".98 .25 .10 1",
                   contype="0", conaffinity="0")
        if textured:
            _add_stripes(distractor, vertical=identical_stripes)
    return mujoco.MjModel.from_xml_string(tostring(root, encoding="unicode"))


def _add_stripes(body, *, vertical):
    for offset in (-0.046, -0.012, 0.022, 0.056):
        position = f"-0.061 {offset} 0" if vertical else f"-0.061 0 {offset}"
        size = ".001 .005 .080" if vertical else ".001 .068 .005"
        SubElement(body, "geom", type="box", pos=position, size=size,
                   rgba=".41 .06 .015 1", contype="0", conaffinity="0")


class CurvedGait:
    """Blend forward and left-turn targets for the repeatable camera trajectory."""

    def __init__(self, trajectory):
        self.trajectory = trajectory

    def sample(self, phases, *, action="forward"):
        forward, stance = self.trajectory.sample(phases, action=action)
        if action != "forward":
            return forward, stance
        turn, _ = self.trajectory.sample(phases, action="turn_left")
        return .58 * forward + .42 * turn, stance


def red_mask(frame):
    bgr = frame.img_bgr.astype(np.int16)
    return (bgr[:, :, 2] - bgr[:, :, 1] > 43) & (bgr[:, :, 2] - bgr[:, :, 0] > 43)


def capture_route(model):
    sim = OctopodSimulation(model=model)
    sim.controller.trajectory = CurvedGait(sim.controller.trajectory)
    for _ in range(250):
        sim.step("stop")
    sim.controller.cpg.reset()
    route = [sim.data.qpos.copy()]
    for _ in range(20):
        for _ in range(100):
            sim.step("forward")
        route.append(sim.data.qpos.copy())
    assert all(warning.number == 0 for warning in sim.data.warning)
    return route


def run(
    sensors, clean_sensor, model, clean_model, route, moving, primary, lidar, depth,
    *, compare_memory=False,
):
    state = mujoco.MjData(model)
    clean_state = mujoco.MjData(clean_model)
    modes = [
        VisualIntergration(
            primary, lidar, depth,
            motion_detector=MotionDetector(compensate_translation=compare_memory or enabled),
            attention_memory=AttentionMemory() if compare_memory and enabled else None,
        )
        for enabled in (False, True)
    ]
    rows = []
    for i, qpos in enumerate(route):
        target_y = .34 + (.18 * math.sin(i * .65) if moving else 0)
        state.qpos[:] = clean_state.qpos[:] = qpos
        state.mocap_pos[0, 1] = clean_state.mocap_pos[0, 1] = target_y
        frame = sensors.capture(state)
        visible_mask = red_mask(frame)
        # A second render without the near post estimates the unoccluded silhouette.
        full_mask = red_mask(clean_sensor.capture(clean_state))
        visible = int(visible_mask.sum())
        full = int(full_mask.sum())
        results = []
        for mode in modes:
            obs = mode.process(frame.img_bgr, frame.depth_m, frame.lidar_ranges_m,
                               camera_view=frame.camera_view)
            cue = obs["rgb"]["attention_source"] in ("motion", "memory")
            info = obs["rgb"]["fovea_info"]
            y = round(info["cy"] * (visible_mask.shape[0] - 1))
            x = round(info["cx"] * (visible_mask.shape[1] - 1))
            results.append((cue, cue and bool(visible_mask[y, x]), obs["motion"]["changed_ratio"],
                            obs["motion"]["has_motion"]))
        if i:
            rows.append((visible, full, results))
    return rows


def report(name, rows, *, compare_memory=False):
    hidden = [i for i, (visible, full, _) in enumerate(rows, 1)
              if full >= 30 and visible <= .15 * full]
    partial = [i for i, (visible, full, _) in enumerate(rows, 1)
               if full >= 30 and .15 * full < visible <= .85 * full]
    visible = [i for i, (count, full, _) in enumerate(rows, 1)
               if full >= 30 and count > .15 * full]
    print(f"{name}: evaluable target {len(visible)}; heavily occluded {hidden}; partial {partial}")
    labels = ("RGB-D, memory off", "RGB-D, memory on") if compare_memory else ("rotation only", "RGB-D")
    episodes = []
    for frame in visible:
        if frame > visible[0] and frame - 1 in hidden:
            end = next((index for index in hidden if index > frame), len(rows) + 1)
            episodes.append((frame, end))

    for mode, label in enumerate(labels):
        cues = sum(result[mode][0] for _, _, result in rows)
        on_target = sum(rows[i-1][2][mode][1] for i in visible)
        hidden_cues = sum(rows[i-1][2][mode][0] for i in hidden)
        raw_detections = sum(result[mode][3] for _, _, result in rows)
        mean_diff = np.mean([result[mode][2] for _, _, result in rows])
        print(label, f"cues={cues}/{len(rows)} target={on_target}/{len(visible)}",
              f"cues while hidden={hidden_cues}/{len(hidden)} raw={raw_detections}/{len(rows)}",
              f"mean changed={mean_diff:.2%}")
        if compare_memory:
            false_cues = sum(result[mode][0] and not result[mode][1] for _, _, result in rows)
            delays = [
                next(
                    (round(0.2 * (index - first), 2) for index in range(first, end)
                     if rows[index-1][2][mode][1]),
                    None,
                )
                for first, end in episodes
            ]
            print(f"  Wrong cues: {false_cues}; reacquisition delays (seconds): {delays}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-memory", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, clean_model = scene_model(), scene_model(False)
    route = capture_route(model)
    w, x, y, z = route[-1][3:7]
    yaw = math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    print("actual MuJoCo body motion", np.round(route[-1][:3] - route[0][:3], 3), "yaw", round(yaw, 1))
    assert np.linalg.norm(route[-1][:2]-route[0][:2]) > .15 and 10 < yaw < 55
    primary, lidar, depth = PrimaryVision().eval(), SecondaryVision().eval(), DepthEncoder(.05, 5)
    with MuJoCoVisionSensors(model, width=192, height=128) as sensors, \
         MuJoCoVisionSensors(clean_model, width=192, height=128) as clean_sensor, torch.inference_mode():
        for moving in (False, True):
            rows = run(
                sensors, clean_sensor, model, clean_model, route, moving, primary, lidar, depth,
                compare_memory=args.attention_memory,
            )
            report("moving target" if moving else "static scene", rows, compare_memory=args.attention_memory)
            assert any(full and visible < .8 * full for visible, full, _ in rows)


if __name__ == "__main__":
    main()
