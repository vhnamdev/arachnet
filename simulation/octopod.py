"""Run the baseline octopod gait in headless MuJoCo."""

import argparse
import math
from dataclasses import dataclass
from typing import Literal
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco
import numpy as np

from nervous_system.subesophageal_ganglion.cpg import LEG_ORDER, OctopodCPG
from nervous_system.subesophageal_ganglion.foot_trajectory import FootTrajectory, GaitAction
from nervous_system.subesophageal_ganglion.inverse_kinematics import OctopodIK
from nervous_system.subesophageal_ganglion.leg_controller import LegController, LegStep

from .vision_sensors import LIDAR_SITE_NAME, RGBD_CAMERA_NAME, ROBOT_GEOM_GROUP


_COXA_M, _FEMUR_M, _TIBIA_M = 0.04, 0.10, 0.13
_FOOT_RADIUS_M = 0.014
_CONTACT_FORCE_N = 0.1
_NOMINAL_DEPTH_M = 0.15
_HIP_YAWS_RAD = np.deg2rad([65, 80, 100, 115, -65, -80, -100, -115])
_HIP_POSITIONS_M = np.array([
    [0.14, 0.08, 0], [0.05, 0.08, 0], [-0.05, 0.08, 0], [-0.14, 0.08, 0],
    [0.14, -0.08, 0], [0.05, -0.08, 0], [-0.05, -0.08, 0], [-0.14, -0.08, 0],
])
_ACTIONS = ("forward", "backward", "turn_left", "turn_right", "stop")
Terrain = Literal["flat", "rough"]


def _model_xml(terrain: Terrain) -> str:
    if terrain not in ("flat", "rough"):
        raise ValueError(f"Unknown terrain: {terrain!r}")

    root = Element("mujoco", model="arachnet_octopod")
    SubElement(root, "compiler", angle="radian")
    SubElement(root, "option", timestep="0.002", integrator="implicitfast")
    defaults = SubElement(root, "default")
    SubElement(defaults, "joint", damping="0.12", armature="0.002")
    SubElement(defaults, "geom", friction="1.1 0.02 0.002")
    world = SubElement(root, "worldbody")
    SubElement(world, "geom", name="floor", type="plane", size="3 3 0.1")
    if terrain == "rough":
        # Fixed heights in meters for the left and right halves of each row.
        for row, (left, right) in enumerate((
            (0.010, 0.024), (0.027, 0.008), (0.015, 0.030),
            (0.021, 0.012), (0.008, 0.027), (0.024, 0.015),
        )):
            x = 0.38 + 0.18 * row
            for side, y, height in (("left", 0.23, left), ("right", -0.23, right)):
                half_height = height / 2.0
                SubElement(
                    world, "geom", name=f"rough_{row}_{side}", type="box",
                    pos=f"{x} {y} {half_height}", size=f"0.065 0.19 {half_height}",
                    rgba="0.43 0.48 0.36 1",
                )
    base_height = _NOMINAL_DEPTH_M + _FOOT_RADIUS_M
    torso = SubElement(world, "body", name="torso", pos=f"0 0 {base_height}")
    SubElement(torso, "freejoint")
    SubElement(torso, "camera", name=RGBD_CAMERA_NAME, pos="0.17 0 0.045",
               xyaxes="0 -1 0 0 0 1", fovy="55")
    SubElement(torso, "site", name=LIDAR_SITE_NAME, pos="0 0 0.07",
               size="0.004", rgba="0 0 0 0")
    robot_group = str(ROBOT_GEOM_GROUP)
    SubElement(torso, "geom", type="box", size="0.17 0.08 0.025", mass="1.0", group=robot_group)
    actuators = SubElement(root, "actuator")

    for leg, origin, mounting_yaw in zip(LEG_ORDER, _HIP_POSITIONS_M, _HIP_YAWS_RAD):
        parent = torso
        position = " ".join(map(str, origin))
        for joint, axis, limits, length, mass in (
            ("yaw", "0 0 1", "-1.2 1.2", _COXA_M, "0.025"),
            ("femur", "0 -1 0", "-1.8 1.8", _FEMUR_M, "0.04"),
            ("knee", "0 -1 0", "-2.9 0.1", _TIBIA_M, "0.035"),
        ):
            name = f"{leg}_{joint}"
            placement = {"pos": position}
            if joint == "yaw":
                placement["axisangle"] = f"0 0 1 {mounting_yaw}"
            parent = SubElement(parent, "body", name=name, **placement)
            SubElement(parent, "joint", name=name, axis=axis, range=limits)
            SubElement(
                parent, "geom", type="capsule", fromto=f"0 0 0 {length} 0 0",
                size="0.009", mass=mass, contype="0", conaffinity="0", group=robot_group,
            )
            SubElement(actuators, "position", joint=name, kp="32", kv="1.2")
            position = f"{length} 0 0"

        SubElement(parent, "geom", name=f"{leg}_sole", type="sphere", pos=position,
                   size=str(_FOOT_RADIUS_M), mass="0.012", group=robot_group)
        SubElement(parent, "site", name=f"{leg}_foot", pos=position, size="0.004")

    return tostring(root, encoding="unicode")


class OctopodSimulation:
    """Connect the analytical gait to a sample 24-DOF MuJoCo robot."""

    def __init__(
        self,
        *,
        contact_feedback: bool = True,
        terrain: Terrain = "flat",
        model: mujoco.MjModel | None = None,
    ):
        self.model = (
            mujoco.MjModel.from_xml_string(_model_xml(terrain)) if model is None else model
        )
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.contact_feedback = contact_feedback
        self._foot_indices = {
            self.model.geom(f"{leg}_sole").id: index for index, leg in enumerate(LEG_ORDER)
        }
        nominal_feet = _HIP_POSITIONS_M + np.column_stack((
            0.16 * np.cos(_HIP_YAWS_RAD),
            0.16 * np.sin(_HIP_YAWS_RAD),
            np.full(len(LEG_ORDER), -_NOMINAL_DEPTH_M),
        ))
        self.controller = LegController(
            OctopodCPG(),
            FootTrajectory(
                nominal_feet, stride_length_m=0.07, swing_height_m=0.035, stance_fraction=0.65
            ),
            OctopodIK(
                _HIP_POSITIONS_M, _HIP_YAWS_RAD,
                coxa_m=_COXA_M, femur_m=_FEMUR_M, tibia_m=_TIBIA_M,
            ),
        )
        joint_ids = self.model.actuator_trnid[:, 0]
        self._joint_qpos = self.model.jnt_qposadr[joint_ids]
        initial = self.controller.step(0, action="stop").joint_angles_rad.ravel()
        self.data.qpos[self._joint_qpos] = initial
        self.data.ctrl[:] = initial
        mujoco.mj_forward(self.model, self.data)

    def foot_normal_forces(self) -> np.ndarray:
        """Return the normal load in newtons for each sole touching world geometry."""
        loads = np.zeros(len(LEG_ORDER))
        wrench = np.zeros(6)
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            if contact.efc_address < 0:
                continue
            first, second = contact.geom
            if self.model.geom_bodyid[first] == 0:
                index = self._foot_indices.get(second)
            elif self.model.geom_bodyid[second] == 0:
                index = self._foot_indices.get(first)
            else:
                continue
            if index is not None:
                mujoco.mj_contactForce(self.model, self.data, contact_id, wrench)
                loads[index] += wrench[0]
        return loads

    def step(self, action: GaitAction = "forward") -> LegStep:
        """Advance the physics and apply targets in model actuator order."""
        contacts = self.foot_normal_forces() >= _CONTACT_FORCE_N if self.contact_feedback else None
        targets = self.controller.step(self.dt, action=action, contact_mask=contacts)
        self.data.ctrl[:] = targets.joint_angles_rad.ravel()
        mujoco.mj_step(self.model, self.data)
        return targets


@dataclass(frozen=True)
class TrialResult:
    displacement_m: np.ndarray
    final_yaw_deg: float
    final_height_m: float
    peak_tilt_deg: float
    stance_without_contact_fraction: float
    peak_extension_m: float


def run_trial(
    *,
    terrain: Terrain,
    action: GaitAction,
    seconds: float,
    contact_feedback: bool,
) -> TrialResult:
    """Measure one deterministic trial from a common standing pose."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Trial duration must be finite and positive")

    sim = OctopodSimulation(terrain=terrain, contact_feedback=False)
    for _ in range(round(0.5 / sim.dt)):
        sim.step("stop")
    # Both variants share the same settling sequence and start with zero extension.
    sim.controller.cpg.reset()
    sim.contact_feedback = contact_feedback
    start = sim.data.qpos[:3].copy()
    peak_extension = 0.0
    peak_tilt = 0.0
    stance_samples = 0
    stance_without_contact = 0
    for _ in range(math.ceil(seconds / sim.dt)):
        targets = sim.step(action)
        loaded = sim.foot_normal_forces() >= _CONTACT_FORCE_N
        stance_samples += np.count_nonzero(targets.in_stance)
        stance_without_contact += np.count_nonzero(targets.in_stance & ~loaded)
        _, qx, qy, _ = sim.data.qpos[3:7]
        up_alignment = 1.0 - 2.0 * (qx**2 + qy**2)
        tilt = math.degrees(math.acos(float(np.clip(up_alignment, -1.0, 1.0))))
        peak_tilt = max(peak_tilt, tilt)
        peak_extension = max(peak_extension, float(targets.stance_extension_m.max()))
    w, x, y, z = sim.data.qpos[3:7]
    yaw_deg = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return TrialResult(
        displacement_m=sim.data.qpos[:3] - start,
        final_yaw_deg=yaw_deg,
        final_height_m=float(sim.data.qpos[2]),
        peak_tilt_deg=peak_tilt,
        stance_without_contact_fraction=stance_without_contact / stance_samples,
        peak_extension_m=peak_extension,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", choices=("flat", "rough"), default="flat")
    parser.add_argument("--action", choices=_ACTIONS, default="forward")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--no-contact-feedback", action="store_true")
    args = parser.parse_args()
    contact_feedback = not args.no_contact_feedback
    try:
        result = run_trial(
            terrain=args.terrain, action=args.action, seconds=args.seconds,
            contact_feedback=contact_feedback,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(
        f"{args.terrain}/{args.action}, contact feedback {'on' if contact_feedback else 'off'}: "
        f"body displacement (m) = {np.round(result.displacement_m, 3)}, "
        f"final yaw = {result.final_yaw_deg:.1f} deg, body height = {result.final_height_m:.3f} m"
    )
    print(
        f"Peak body tilt: {result.peak_tilt_deg:.2f} deg; "
        f"stance samples without contact: {result.stance_without_contact_fraction:.2%}; "
        f"peak contact correction: {1000 * result.peak_extension_m:.1f} mm"
    )


if __name__ == "__main__":
    main()
