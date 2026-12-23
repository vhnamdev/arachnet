"""A fast 2D stand-in for the robot and one object, run as many copies in parallel.

Walking and turning speeds were measured from the MuJoCo robot. Sensor errors are about
as large as those measured by `experiments.brain_inputs`.
"""

import math

import numpy as np

from interfaces.motor import COMMANDS
from interfaces.sensory import SensoryEncoder


DECISION_S = 0.2
WALK_M_S = 0.125
TURN_RAD_S = math.radians(23.5)
HALF_VIEW_RAD = math.radians(38)

_STEP_ERROR = 0.10
_BEARING_ERROR_RAD = math.radians(0.3)
_DISTANCE_ERROR_M = 0.04
_SPEED_ERROR_M_S = 0.01
_WIDTH_ERROR_M = 0.025
_MIN_DISTANCE_M = 0.30
_SWITCH_COST = 0.05


class TurnArena:
    """Reward each decision that ends with the object in the camera's view."""

    def __init__(self, copies: int, encoder: SensoryEncoder, seed: int):
        self.copies = copies
        self.encoder = encoder
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> dict[str, np.ndarray]:
        rng, count = self._rng, self.copies
        bearing = rng.uniform(-math.pi, math.pi, count)
        course = rng.uniform(-math.pi, math.pi, count)
        # Both vectors are kept in the robot's own frame: forward, left.
        self.position = rng.uniform(0.8, 2.0, count)[:, None] * _unit(bearing)
        self.velocity = rng.uniform(0.0, 0.12, count)[:, None] * _unit(course)
        self.width = rng.uniform(0.08, 0.22, count)
        self._last = np.zeros(count, dtype=int)
        return self.observe()

    @property
    def bearing(self) -> np.ndarray:
        return np.arctan2(self.position[:, 1], self.position[:, 0])

    @property
    def in_view(self) -> np.ndarray:
        return np.abs(self.bearing) <= HALF_VIEW_RAD

    def step(self, command: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Apply one command index per copy and return the next drive and the reward."""
        scale = DECISION_S * (1 + _STEP_ERROR * self._rng.standard_normal(self.copies))
        walk = np.array([0, WALK_M_S, -WALK_M_S, 0, 0])[command] * scale
        turn = np.array([0, 0, 0, TURN_RAD_S, -TURN_RAD_S])[command] * scale
        self.position = self.position + self.velocity * DECISION_S
        self.position[:, 0] -= walk
        cos, sin = np.cos(turn), np.sin(turn)
        for vector in (self.position, self.velocity):
            x, y = vector.T.copy()
            vector[:] = np.stack((cos * x + sin * y, cos * y - sin * x), axis=1)
        distance = np.linalg.norm(self.position, axis=1, keepdims=True)
        self.position *= np.maximum(1.0, _MIN_DISTANCE_M / np.maximum(distance, 1e-6))
        reward = self.in_view - _SWITCH_COST * (command != self._last)
        self._last = command.copy()
        return self.observe(), reward

    def observe(self) -> dict[str, np.ndarray]:
        noise = self._rng.standard_normal((5, self.copies))
        distance = np.linalg.norm(self.position, axis=1)
        closing = -(self.velocity * self.position).sum(1) / distance
        seen = self.in_view
        fields = {
            "bearing_rad": self.bearing + _BEARING_ERROR_RAD * noise[0],
            "distance_m": distance + _DISTANCE_ERROR_M * noise[1],
            "speed_m_s": np.linalg.norm(self.velocity, axis=1) + _SPEED_ERROR_M_S * noise[2],
            "closing_m_s": closing + _SPEED_ERROR_M_S * noise[3],
            # Vision measures width only once the camera has seen the object.
            "width_m": np.where(seen, self.width + _WIDTH_ERROR_M * noise[4], np.nan),
            "in_view": seen,
            "certainty": np.where(seen, 0.9, 0.0),
            "position_confidence": np.ones(self.copies),
            "is_target": np.ones(self.copies, dtype=bool),
        }
        return self.encoder.encode_arrays(**{k: v[:, None] for k, v in fields.items()})


def turn_by_rule(arena: TurnArena) -> np.ndarray:
    """Return the hand-written reference: turn the short way until the object is in view."""
    side = np.where(arena.bearing > 0, COMMANDS.index("turn_left"), COMMANDS.index("turn_right"))
    return np.where(np.abs(arena.bearing) < 0.8 * HALF_VIEW_RAD, COMMANDS.index("stop"), side)


def _unit(angle: np.ndarray) -> np.ndarray:
    return np.stack((np.cos(angle), np.sin(angle)), axis=1)
