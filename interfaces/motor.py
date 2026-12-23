"""Turn descending activity into one of the gait commands LegController accepts."""

from dataclasses import dataclass

import numpy as np

from nervous_system.subesophageal_ganglion.foot_trajectory import GaitAction


COMMANDS: tuple[GaitAction, ...] = ("stop", "forward", "backward", "turn_left", "turn_right")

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
    """Compare the two sides: equal drive walks, unequal drive turns to the stronger side.

    Every command gets a score that is linear in the rates, and the highest score wins.
    Training can therefore explore by sampling commands from the same scores.
    """

    def __init__(self, *, min_drive: float = 0.15, min_turn: float = 0.15):
        if not (0 < min_drive < 1 and 0 < min_turn < 1):
            raise ValueError("Thresholds must be between 0 and 1")
        self.min_drive = min_drive
        self.min_turn = min_turn

    def readout(self, neurons: int) -> tuple[np.ndarray, np.ndarray]:
        """Return weights (commands, 2 sides, neurons) and offsets in COMMANDS order."""
        if neurons < 4:
            raise ValueError("Expected at least 4 descending neurons per side")
        split = neurons - max(1, round(_BACKWARD_FRACTION * neurons))
        forward, turn, backward = np.zeros((3, 2, neurons))
        forward[:, :split] = 0.5 / split
        turn[0, :split], turn[1, :split] = 1 / split, -1 / split
        backward[:, split:] = 0.5 / (neurons - split)
        weights = np.stack((np.zeros_like(forward), forward, backward,
                            forward + turn, forward - turn))
        return weights, np.array([self.min_drive, 0.0, 0.0, -self.min_turn, -self.min_turn])

    def decode(self, descending: np.ndarray) -> MotorCommand:
        """Read rates shaped (..., 2 sides, neurons per side), averaging leading time steps."""
        rates = np.asarray(descending, dtype=float)
        if rates.ndim < 2 or rates.shape[-2] != 2:
            raise ValueError("Expected (..., 2 sides, neurons per side)")
        if rates.size == 0 or not np.isfinite(rates).all():
            raise ValueError("Descending rates must be finite and not empty")
        weights, offsets = self.readout(rates.shape[-1])
        rates = rates.reshape(-1, *rates.shape[-2:]).mean(axis=0)
        drives = np.tensordot(weights, rates, axes=2)
        action = COMMANDS[int(np.argmax(drives + offsets))]
        return MotorCommand(action, forward=float(drives[1]),
                            turn=float(drives[3] - drives[1]), backward=float(drives[2]))
