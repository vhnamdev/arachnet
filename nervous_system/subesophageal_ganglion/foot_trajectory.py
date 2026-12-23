import math
from typing import Literal

import numpy as np

from .cpg import LEG_ORDER


GaitAction = Literal["forward", "backward", "turn_left", "turn_right", "stop"]
_PHASE_BOUNDARY_TOLERANCE = 1e-12


class FootTrajectory:
    """Sample gait targets in the body frame (x forward, y left, z up)."""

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
        x, y = self._nominal_feet_m[:, :2].T
        max_radius = np.max(np.hypot(x, y))
        self._left_turn_xy = np.column_stack((-y, x))
        if max_radius > 0:
            self._left_turn_xy /= max_radius
        self.stride_length_m = stride_length_m
        self.swing_height_m = swing_height_m
        self.stance_fraction = stance_fraction

    def sample(
        self, phases: np.ndarray, *, action: GaitAction = "forward"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (xyz targets in meters, stance mask), both in LEG_ORDER."""
        phases = np.asarray(phases, dtype=float)
        if phases.shape != (len(LEG_ORDER),) or not np.isfinite(phases).all():
            raise ValueError("Expected one finite phase in radians per leg")

        targets_m = self._nominal_feet_m.copy()
        if action == "stop":
            return targets_m, np.ones(len(LEG_ORDER), dtype=bool)

        cycle = np.remainder(phases, math.tau) / math.tau
        # Give both alternating groups a consistent classification at transitions.
        tolerance = min(
            _PHASE_BOUNDARY_TOLERANCE,
            0.25 * min(self.stance_fraction, 1.0 - self.stance_fraction),
        )
        at_cycle_start = (cycle <= tolerance) | (cycle >= 1.0 - tolerance)
        at_swing_start = np.abs(cycle - self.stance_fraction) <= tolerance
        cycle = np.where(at_cycle_start, 0.0, cycle)
        cycle = np.where(at_swing_start, self.stance_fraction, cycle)
        in_stance = cycle < self.stance_fraction
        # Travel opposite the requested body motion in stance, then return in swing.
        progress = np.where(
            in_stance,
            cycle / self.stance_fraction,
            (1.0 - cycle) / (1.0 - self.stance_fraction),
        )
        angle = math.pi * progress

        horizontal = 0.5 * self.stride_length_m * np.cos(angle)
        if action == "forward":
            targets_m[:, 0] += horizontal
        elif action == "backward":
            targets_m[:, 0] -= horizontal
        elif action == "turn_left":
            targets_m[:, :2] += horizontal[:, None] * self._left_turn_xy
        elif action == "turn_right":
            targets_m[:, :2] -= horizontal[:, None] * self._left_turn_xy
        else:
            raise ValueError(f"Unknown gait action: {action!r}")
        targets_m[:, 2] += np.where(
            in_stance, 0.0, self.swing_height_m * np.sin(angle) ** 2
        )
        return targets_m, in_stance
