import math

import numpy as np

from .cpg import LEG_ORDER


class FootTrajectory:
    """Sample forward gait targets in the robot body frame (x forward, z up)."""

    def __init__(
        self,
        nominal_feet_m: np.ndarray,
        *,
        stride_length_m: float = 0.10,
        swing_height_m: float = 0.04,
        stance_fraction: float = 0.5,
    ):
        nominal_feet_m = np.asarray(nominal_feet_m, dtype=float)
        if nominal_feet_m.shape != (len(LEG_ORDER), 3) or not np.isfinite(
            nominal_feet_m
        ).all():
            raise ValueError("Expected one finite (x, y, z) foot position per leg")
        if not math.isfinite(stride_length_m) or stride_length_m < 0:
            raise ValueError("stride_length_m must be finite and nonnegative")
        if not math.isfinite(swing_height_m) or swing_height_m < 0:
            raise ValueError("swing_height_m must be finite and nonnegative")
        if not 0 < stance_fraction < 1:
            raise ValueError("stance_fraction must be between 0 and 1")

        self._nominal_feet_m = nominal_feet_m.copy()
        self.stride_length_m = stride_length_m
        self.swing_height_m = swing_height_m
        self.stance_fraction = stance_fraction

    def sample(self, phases: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (xyz targets in meters, stance mask), both in LEG_ORDER."""
        phases = np.asarray(phases, dtype=float)
        if phases.shape != (len(LEG_ORDER),) or not np.isfinite(phases).all():
            raise ValueError("Expected one finite phase in radians per leg")

        cycle = np.remainder(phases, math.tau) / math.tau
        in_stance = cycle < self.stance_fraction
        # Travel from front to rear in stance, then retrace toward the front in swing.
        progress = np.where(
            in_stance,
            cycle / self.stance_fraction,
            (1.0 - cycle) / (1.0 - self.stance_fraction),
        )
        angle = math.pi * progress

        targets_m = self._nominal_feet_m.copy()
        targets_m[:, 0] += 0.5 * self.stride_length_m * np.cos(angle)
        targets_m[:, 2] += np.where(
            in_stance, 0.0, self.swing_height_m * np.sin(angle) ** 2
        )
        return targets_m, in_stance
