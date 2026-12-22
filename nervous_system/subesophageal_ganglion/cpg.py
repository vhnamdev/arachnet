import math

import numpy as np


# Front to rear on each side. Phase arrays use this order.
LEG_ORDER = (
    "left_front",
    "left_mid_front",
    "left_mid_rear",
    "left_rear",
    "right_front",
    "right_mid_front",
    "right_mid_rear",
    "right_rear",
)
_ALTERNATING_PHASE_OFFSETS = np.pi * np.array([0, 1, 0, 1, 1, 0, 1, 0])


class OctopodCPG:
    """Generate eight coupled leg phases in radians, ordered by LEG_ORDER."""

    def __init__(
        self, *, frequency_hz: float = 1.0, coupling_strength: float = 2.0
    ):
        if not math.isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("frequency_hz must be finite and positive")
        if not math.isfinite(coupling_strength) or coupling_strength < 0:
            raise ValueError("coupling_strength must be finite and nonnegative")
        self.frequency_hz = frequency_hz
        self.coupling_strength = coupling_strength
        self.reset()

    def reset(self, phases: np.ndarray | None = None) -> None:
        """Start in the alternating gait or use supplied initial phases."""
        initial = (
            _ALTERNATING_PHASE_OFFSETS if phases is None else np.asarray(phases, dtype=float)
        )
        if initial.shape != (len(LEG_ORDER),) or not np.isfinite(initial).all():
            raise ValueError("Expected one finite initial phase per leg")
        self._phases = np.remainder(initial, math.tau)

    def step(self, dt: float) -> np.ndarray:
        """Advance by dt seconds and return the current phases in [0, 2π)."""
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")

        # Integrate coupling in a frame that rotates at the base gait frequency.
        # Limit the Euler step size relative to the coupling strength.
        coupling_time = self.coupling_strength * dt
        substeps = max(1, math.ceil(4 * coupling_time))
        gain = coupling_time / substeps
        for _ in range(substeps):
            relative_phases = self._phases - _ALTERNATING_PHASE_OFFSETS
            pairwise_error = relative_phases[None, :] - relative_phases[:, None]
            self._phases += gain * np.sin(pairwise_error).mean(axis=1)

        self._phases = np.remainder(
            self._phases + math.tau * self.frequency_hz * dt, math.tau
        )
        return self._phases.copy()
