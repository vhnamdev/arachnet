import math

import numpy as np

from .cpg import LEG_ORDER


class OctopodIK:
    """Solve yaw, femur pitch and knee pitch for eight identical 3-DOF legs."""

    def __init__(
        self,
        hip_positions_m: np.ndarray,
        hip_yaws_rad: np.ndarray,
        *,
        coxa_m: float,
        femur_m: float,
        tibia_m: float,
    ):
        hip_positions_m = np.asarray(hip_positions_m, dtype=float)
        hip_yaws_rad = np.asarray(hip_yaws_rad, dtype=float)
        if hip_positions_m.shape != (len(LEG_ORDER), 3) or not np.isfinite(
            hip_positions_m
        ).all():
            raise ValueError("Expected one finite (x, y, z) hip position per leg")
        if hip_yaws_rad.shape != (len(LEG_ORDER),) or not np.isfinite(hip_yaws_rad).all():
            raise ValueError("Expected one finite hip mounting yaw per leg")
        if not all(
            math.isfinite(length) and length > 0 for length in (coxa_m, femur_m, tibia_m)
        ):
            raise ValueError("Coxa, femur and tibia lengths must be finite and positive")

        self._hip_positions_m = hip_positions_m.copy()
        self._hip_yaws_rad = hip_yaws_rad.copy()
        self._coxa_m = coxa_m
        self._femur_m = femur_m
        self._tibia_m = tibia_m

    def solve(self, foot_targets_m: np.ndarray) -> np.ndarray:
        """Convert body-frame targets to joint angles in radians, in LEG_ORDER.

        Mounting yaw is measured from body +x toward +y. Positive femur pitch
        raises the femur. Knee pitch is relative to the femur, with the knee
        straight at zero. This solver uses the nonpositive knee branch.
        """
        foot_targets_m = np.asarray(foot_targets_m, dtype=float)
        if foot_targets_m.shape != self._hip_positions_m.shape or not np.isfinite(
            foot_targets_m
        ).all():
            raise ValueError("Expected one finite (x, y, z) foot target per leg")

        x, y, z = (foot_targets_m - self._hip_positions_m).T
        radial = np.hypot(x, y)
        body_yaw = np.arctan2(y, x)
        joint_yaw = (body_yaw - self._hip_yaws_rad + math.pi) % math.tau - math.pi
        # A target on the yaw axis has no unique azimuth. Use the mounting yaw.
        joint_yaw = np.where(radial == 0, 0.0, joint_yaw)

        planar_x = radial - self._coxa_m
        femur = self._femur_m
        tibia = self._tibia_m
        knee_cos = (planar_x**2 + z**2 - femur**2 - tibia**2) / (2.0 * femur * tibia)
        unreachable = np.abs(knee_cos) > 1.0 + 1e-9
        if np.any(unreachable):
            legs = ", ".join(LEG_ORDER[index] for index in np.flatnonzero(unreachable))
            raise ValueError(f"Foot targets outside the leg workspace: {legs}")

        knee = -np.arccos(np.clip(knee_cos, -1.0, 1.0))
        femur_pitch = np.arctan2(z, planar_x) - np.arctan2(
            tibia * np.sin(knee), femur + tibia * np.cos(knee)
        )
        return np.column_stack((joint_yaw, femur_pitch, knee))

    def forward(self, joint_angles_rad: np.ndarray) -> np.ndarray:
        """Convert eight sets of joint angles into body-frame foot positions."""
        angles = np.asarray(joint_angles_rad, dtype=float)
        if angles.shape != self._hip_positions_m.shape or not np.isfinite(angles).all():
            raise ValueError("Expected three finite joint angles per leg")

        yaw, femur_pitch, knee = angles.T
        azimuth = self._hip_yaws_rad + yaw
        tibia_pitch = femur_pitch + knee
        radial = (
            self._coxa_m
            + self._femur_m * np.cos(femur_pitch)
            + self._tibia_m * np.cos(tibia_pitch)
        )
        z = self._femur_m * np.sin(femur_pitch) + self._tibia_m * np.sin(tibia_pitch)
        relative_feet = np.column_stack((radial * np.cos(azimuth), radial * np.sin(azimuth), z))
        return self._hip_positions_m + relative_feet
