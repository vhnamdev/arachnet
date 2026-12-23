"""Turn descending activity into one of the gait commands LegController accepts."""

from dataclasses import dataclass

import numpy as np

from nervous_system.subesophageal_ganglion.foot_trajectory import GaitAction


# The last quarter of each side's descending neurons asks for walking backward. The code
# as a whole is an engineering choice, since the spider's descending code is not known.
_BACKWARD_FRACTION = 0.25


@dataclass(frozen=True)
class MotorCommand:
    action: GaitAction
    # Mean drive of both sides, 0-1.
    forward: float
    # Left minus right drive. Positive turns left.
    turn: float
    backward: float


class MotorDecoder:
    """Compare the two sides: equal drive walks, unequal drive turns to the stronger side."""

    def __init__(self, *, min_drive: float = 0.15, min_turn: float = 0.15):
        if not (0 < min_drive < 1 and 0 < min_turn < 1):
            raise ValueError("Thresholds must be between 0 and 1")
        self.min_drive = min_drive
        self.min_turn = min_turn

    def decode(self, descending: np.ndarray) -> MotorCommand:
        """Read rates shaped (..., 2 sides, neurons per side), averaging leading time steps."""
        rates = np.asarray(descending, dtype=float)
        if rates.ndim < 2 or rates.shape[-2] != 2 or rates.shape[-1] < 4:
            raise ValueError("Expected (..., 2 sides, at least 4 neurons per side)")
        if rates.size == 0 or not np.isfinite(rates).all():
            raise ValueError("Descending rates must be finite and not empty")
        rates = rates.reshape(-1, *rates.shape[-2:]).mean(axis=0)
        split = rates.shape[1] - max(1, round(_BACKWARD_FRACTION * rates.shape[1]))
        left, right = rates[:, :split].mean(axis=1)
        forward, turn = float(left + right) / 2, float(left - right)
        backward = float(rates[:, split:].mean())

        if backward >= self.min_drive and backward > forward:
            action: GaitAction = "backward"
        elif abs(turn) >= self.min_turn:
            action = "turn_left" if turn > 0 else "turn_right"
        elif forward >= self.min_drive:
            action = "forward"
        else:
            action = "stop"
        return MotorCommand(action, forward, turn, backward)
