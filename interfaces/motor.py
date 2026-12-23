"""Turn descending activity into one of the gait commands LegController accepts."""

from dataclasses import dataclass

import numpy as np

from nervous_system.subesophageal_ganglion.foot_trajectory import GaitAction


COMMANDS: tuple[GaitAction, ...] = ("stop", "forward", "backward", "turn_left", "turn_right")

# Each side's descending neurons split into four equal groups. The turn group of the left
# half turns left and that of the right half turns right; the others act for both sides.
# Flies have descending neurons that stop walking, but the code of a spider's descending
# neurons is not known, so the groups and their sizes are assumptions.
GROUPS = ("forward", "backward", "turn", "stop")


@dataclass(frozen=True)
class MotorCommand:
    action: GaitAction
    # Mean rate of the neurons that ask for each command, 0-1, in COMMANDS order.
    drives: tuple[float, ...]


class MotorDecoder:
    """Let each command's own neurons speak for it: the most active group wins.

    The scores are linear in the rates, so training can explore by sampling commands from
    them. Silence means "stop" on the robot, because `COMMANDS` lists it first.
    """

    def readout(self, neurons: int) -> np.ndarray:
        """Return weights shaped (commands, 2 sides, neurons) in COMMANDS order."""
        size, rest = divmod(neurons, len(GROUPS))
        if size == 0 or rest:
            raise ValueError("Descending neurons per side must split into four equal groups")
        forward, backward, turn, stop = (
            slice(i * size, (i + 1) * size) for i in range(len(GROUPS)))
        weights = np.zeros((len(COMMANDS), 2, neurons))
        for action, group in (("stop", stop), ("forward", forward), ("backward", backward)):
            weights[COMMANDS.index(action), :, group] = 0.5 / size
        for side, action in enumerate(("turn_left", "turn_right")):
            weights[COMMANDS.index(action), side, turn] = 1 / size
        return weights

    def decode(self, descending: np.ndarray) -> MotorCommand:
        """Read rates shaped (..., 2 sides, neurons per side), averaging leading time steps."""
        rates = np.asarray(descending, dtype=float)
        if rates.ndim < 2 or rates.shape[-2] != 2:
            raise ValueError("Expected (..., 2 sides, neurons per side)")
        if rates.size == 0 or not np.isfinite(rates).all():
            raise ValueError("Descending rates must be finite and not empty")
        rates = rates.reshape(-1, *rates.shape[-2:]).mean(axis=0)
        drives = np.tensordot(self.readout(rates.shape[-1]), rates, axes=2)
        return MotorCommand(COMMANDS[int(np.argmax(drives))], tuple(drives.tolist()))
