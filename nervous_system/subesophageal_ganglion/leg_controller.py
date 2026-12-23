from dataclasses import dataclass

import numpy as np

from .cpg import LEG_ORDER, OctopodCPG
from .foot_trajectory import FootTrajectory, GaitAction
from .inverse_kinematics import OctopodIK


_MAX_EXTENSION_M = 0.012
_EXTENSION_SPEED_M_S = 0.05
_RETRACTION_SPEED_M_S = 0.15


@dataclass(frozen=True)
class LegStep:
    """Targets for one control tick, with rows in the shared LEG_ORDER."""

    phases_rad: np.ndarray
    foot_targets_m: np.ndarray
    joint_angles_rad: np.ndarray
    in_stance: np.ndarray
    stance_extension_m: np.ndarray


class LegController:
    """Generate joint targets from the CPG and a requested gait action."""

    def __init__(
        self, cpg: OctopodCPG, trajectory: FootTrajectory, ik: OctopodIK
    ):
        self.cpg = cpg
        self.trajectory = trajectory
        self.ik = ik
        self._extension_m = np.zeros(len(LEG_ORDER))

    def step(
        self,
        dt: float,
        *,
        action: GaitAction = "forward",
        contact_mask: np.ndarray | None = None,
    ) -> LegStep:
        """Advance by dt seconds and produce eight feet and 24 joint targets."""
        if contact_mask is not None:
            contact_mask = np.asarray(contact_mask)
            if contact_mask.shape != (len(LEG_ORDER),) or contact_mask.dtype != np.bool_:
                raise ValueError("Expected one Boolean contact value per leg in LEG_ORDER")

        previous_phases = self.cpg.step(0.0)
        phases = self.cpg.step(dt)
        try:
            feet, in_stance = self.trajectory.sample(phases, action=action)
            extension = self._contact_extension(dt, in_stance, contact_mask)
            feet[:, 2] -= extension
            angles = self.ik.solve(feet)
        except ValueError:
            # A rejected target should not consume a tick of the gait.
            self.cpg.reset(previous_phases)
            raise

        self._extension_m = extension
        return LegStep(
            phases_rad=phases,
            foot_targets_m=feet,
            joint_angles_rad=angles,
            in_stance=in_stance,
            stance_extension_m=extension.copy(),
        )

    def _contact_extension(
        self, dt: float, in_stance: np.ndarray, contact_mask: np.ndarray | None
    ) -> np.ndarray:
        if contact_mask is None:
            return np.zeros_like(self._extension_m)

        # Keep a loaded stance foot at its corrected depth until swing starts.
        extension = self._extension_m.copy()
        extension[in_stance & ~contact_mask] += _EXTENSION_SPEED_M_S * dt
        extension[~in_stance] -= _RETRACTION_SPEED_M_S * dt
        return np.clip(extension, 0.0, _MAX_EXTENSION_M)
