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
# The same border between approaching and waiting as in `core.action_rules`.
NEAR_M = 0.60

_STEP_ERROR = 0.10
_BEARING_ERROR_RAD = math.radians(0.3)
_DISTANCE_ERROR_M = 0.04
_SPEED_ERROR_M_S = 0.01
_WIDTH_ERROR_M = 0.025
_MIN_DISTANCE_M = 0.30
_TOUCH_M = 0.32
_TOUCH_COST = 0.5
_SWITCH_COST = 0.05
# Small guides toward each skill. They stay well below the lesson's own reward, so a brain
# cannot live off them without solving the lesson.
_TURN_GUIDE = 0.2
_LOSS_COST = 0.5
_IDLE_COST = 0.2
# Sensing the distance is off by a few centimeters, so the border itself is not judged.
import os
_BORDER_M = float(os.environ.get('BORDER', 0.05))

# Every kind of reward and penalty, in the order of `Arena.kinds`. All lessons share the
# same guides, so no lesson teaches against another.
REWARD_KINDS = ("lesson", "touch", "switch", "turning", "losing", "idling")


class Arena:
    """Move the robot and the object. Each lesson adds its own scenes and reward."""

    decisions: int
    # Share of the last second that must succeed for a run to count as solved.
    steady: float
    # Mean reward per decision that a brain may be content with, 80 to 95% of what the
    # hand-written rule for the lesson earns.
    satisfying_reward: float
    # Only a lesson about making room still pays for the right answer while touching.
    pays_while_touching = False
    distance_m: tuple[float, float]
    speed_m_s: tuple[float, float]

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
        self.position = rng.uniform(*self.distance_m, count)[:, None] * _unit(bearing)
        self.velocity = rng.uniform(*self.speed_m_s, count)[:, None] * _unit(course)
        self.width = rng.uniform(0.08, 0.22, count)
        self._last = np.zeros(count, dtype=int)
        return self.observe()

    @property
    def bearing(self) -> np.ndarray:
        return np.arctan2(self.position[:, 1], self.position[:, 0])

    @property
    def distance(self) -> np.ndarray:
        return np.linalg.norm(self.position, axis=1)

    @property
    def in_view(self) -> np.ndarray:
        return np.abs(self.bearing) <= HALF_VIEW_RAD

    def step(self, command: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Apply one command index per copy and return the next drive and the reward."""
        scale = DECISION_S * (1 + _STEP_ERROR * self._rng.standard_normal(self.copies))
        walk = np.array([0, WALK_M_S, -WALK_M_S, 0, 0])[command] * scale
        turn = np.array([0, 0, 0, TURN_RAD_S, -TURN_RAD_S])[command] * scale
        before, was_seen, was_left = self.distance, self.in_view, np.sign(self.bearing)
        self.position = self.position + self.velocity * DECISION_S
        self.position[:, 0] -= walk
        cos, sin = np.cos(turn), np.sin(turn)
        for vector in (self.position, self.velocity):
            x, y = vector.T.copy()
            vector[:] = np.stack((cos * x + sin * y, cos * y - sin * x), axis=1)
        distance = np.linalg.norm(self.position, axis=1, keepdims=True)
        self.position *= np.maximum(1.0, _MIN_DISTANCE_M / np.maximum(distance, 1e-6))
        self.kinds = self._judge(command, before, was_seen, was_left)
        self._last = command.copy()
        return self.observe(), self.kinds.sum(1)

    def _judge(self, command, before, was_seen, was_left) -> np.ndarray:
        """Return each kind of reward and penalty, shaped (copies, kinds)."""
        turned = np.array([0, 0, 0, 1, -1])[command]
        idle = np.isin(command, [COMMANDS.index("stop"), COMMANDS.index("backward")])
        touching = self.distance <= _TOUCH_M
        return np.stack((
            np.where(touching & (not self.pays_while_touching), 0.0, self._reward(command, before)),
            -_TOUCH_COST * touching,
            -_SWITCH_COST * (command != self._last),
            # Out of view, turning the short way pays and turning the long way costs.
            _TURN_GUIDE * np.where(was_seen, 0, turned * was_left),
            -_LOSS_COST * (was_seen & ~self.in_view),
            -_IDLE_COST * (was_seen & idle & (before > NEAR_M + _BORDER_M)),
        ), axis=1)

    def observe(self) -> dict[str, np.ndarray]:
        noise = self._rng.standard_normal((5, self.copies))
        distance = self.distance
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


class TurnArena(Arena):
    """Lesson 1: get the object into the camera's view and keep it there."""

    decisions = 40
    steady = 1.0
    satisfying_reward = 0.60
    distance_m = (0.8, 2.0)
    speed_m_s = (0.0, 0.12)

    def _reward(self, command: np.ndarray, before: np.ndarray) -> np.ndarray:
        return self.in_view.astype(float)

    @property
    def succeeding(self) -> np.ndarray:
        return self.in_view

    def rule(self) -> np.ndarray:
        """Return the hand-written reference: turn the short way until it is in view."""
        side = np.where(
            self.bearing > 0, COMMANDS.index("turn_left"), COMMANDS.index("turn_right"))
        seen = np.abs(self.bearing) < 0.8 * HALF_VIEW_RAD
        return np.where(seen, COMMANDS.index("stop"), side)


class DistanceArena(Arena):
    """Between lessons 1 and 2: back off when too close, stand still when near, walk up when far.

    The object is already in front, and each run mostly asks for one of the three answers.
    All answers pay the same.
    """

    decisions = 16
    steady = 0.8
    satisfying_reward = 0.75
    pays_while_touching = True
    distance_m = (1.1, 1.6)
    speed_m_s = (0.0, 0.02)

    _TOO_CLOSE_START_M, _NEAR_START_M = (0.31, 0.36), (0.44, 0.54)
    _APPROACH_M_S = (0.04, 0.08)
    # Below the first distance only backing off is right, above the second only standing still.
    _MAKE_ROOM_M = (0.35, 0.40)
    _BEARING_RAD = math.radians(20)

    def reset(self) -> dict[str, np.ndarray]:
        super().reset()
        rng, count = self._rng, self.copies
        bearing = rng.uniform(-self._BEARING_RAD, self._BEARING_RAD, count)
        kind = rng.integers(0, 3, count)
        self.starts_far = kind == 2
        distance = np.choose(kind, [
            rng.uniform(*self._TOO_CLOSE_START_M, count),
            rng.uniform(*self._NEAR_START_M, count), self.distance])
        self.position = distance[:, None] * _unit(bearing)
        # An object that starts too close keeps coming, so backing off stays the right answer.
        toward = bearing + math.pi + rng.uniform(-0.4, 0.4, count)
        speed = np.where(kind == 0, rng.uniform(*self._APPROACH_M_S, count),
                         np.linalg.norm(self.velocity, axis=1))
        self.velocity = speed[:, None] * _unit(toward)
        return self.observe()

    def _reward(self, command: np.ndarray, before: np.ndarray) -> np.ndarray:
        only_back, only_stop = self._MAKE_ROOM_M
        close = (((command == COMMANDS.index("backward")) & (before < only_stop))
                 | ((command == COMMANDS.index("stop")) & (before > only_back)))
        self._right = np.where(self.starts_far, command == COMMANDS.index("forward"), close)
        return self._right.astype(float)

    @property
    def succeeding(self) -> np.ndarray:
        return self._right

    def rule(self) -> np.ndarray:
        """Return the hand-written reference: make room, stand still or walk up."""
        walk = np.where(self.distance < NEAR_M, COMMANDS.index("stop"), COMMANDS.index("forward"))
        make_room = self.distance < np.mean(self._MAKE_ROOM_M)
        return np.where(make_room, COMMANDS.index("backward"), walk)


class HuntArena(Arena):
    """Lesson 2: walk up to a small moving object, then stand still within reach of it.

    The reward pays for outcomes: a little for seeing the object, more for getting closer
    and most for waiting nearby. Backing off costs as much as coming closer earns.
    Bumping into the object costs more.
    """

    decisions = 80
    steady = 0.6
    satisfying_reward = 0.50
    distance_m = (0.8, 1.6)
    speed_m_s = (0.02, 0.05)

    def _reward(self, command: np.ndarray, before: np.ndarray) -> np.ndarray:
        gained = np.maximum(before, NEAR_M) - np.maximum(self.distance, NEAR_M)
        closer = np.clip(gained / (WALK_M_S * DECISION_S), -1, 1)
        near = self.in_view & (self.distance > _TOUCH_M) & (self.distance <= NEAR_M)
        self._waiting = near & (command == COMMANDS.index("stop"))
        return np.where(self._waiting, 1.0, 0.1 * self.in_view + 0.4 * closer)

    @property
    def succeeding(self) -> np.ndarray:
        return self._waiting

    def rule(self) -> np.ndarray:
        """Return the hand-written reference: turn, walk up, stand still, make room."""
        side = np.where(
            self.bearing > 0, COMMANDS.index("turn_left"), COMMANDS.index("turn_right"))
        near = self.distance < NEAR_M - 0.03
        ahead = np.abs(self.bearing) < np.where(near, 0.8, 0.4) * HALF_VIEW_RAD
        walk = np.where(near, COMMANDS.index("stop"), COMMANDS.index("forward"))
        walk = np.where(self.distance < _TOUCH_M + 0.05, COMMANDS.index("backward"), walk)
        return np.where(ahead, walk, side)


class HuntPracticeArena(HuntArena):
    """The hunt as it is trained: half of the runs start around the border between walking and
    waiting, so the brain practices the hardest part more often. Scoring uses `HuntArena`."""

    _BORDER_START_M = (0.40, 0.85)
    _BEARING_RAD = math.radians(60)

    def reset(self) -> dict[str, np.ndarray]:
        super().reset()
        rng, count = self._rng, self.copies
        at_border = rng.random(count) < 0.5
        bearing = rng.uniform(-self._BEARING_RAD, self._BEARING_RAD, count)
        start = rng.uniform(*self._BORDER_START_M, count)[:, None] * _unit(bearing)
        self.position = np.where(at_border[:, None], start, self.position)
        return self.observe()


class HiddenArena(TurnArena):
    """Memory lesson: the object is sensed briefly, then nothing is sensed for two seconds.

    It starts behind on one side. The time is just enough to get it into view for a brain that
    keeps turning while it is hidden, and too short for one that stands still until it is back.
    """

    decisions = 24
    satisfying_reward = 0.25
    distance_m = (0.8, 1.6)
    speed_m_s = (0.0, 0.02)
    SHOWN, HIDDEN = 3, int(os.environ.get('GONE', 10))
    remembers = True

    def reset(self):
        self.clock = 0
        super().reset()
        rng, count = self._rng, self.copies
        bearing = np.radians(rng.uniform(85, 112, count)) * rng.choice([-1, 1], count)
        self.position = self.distance[:, None] * _unit(bearing)
        self._side = np.sign(bearing)
        return self.observe()

    def step(self, command):
        self.clock += 1
        return super().step(command)

    def observe(self):
        seen = super().observe()
        if self.SHOWN <= self.clock < self.SHOWN + self.HIDDEN:
            seen = {name: np.zeros_like(drive) for name, drive in seen.items()}
        return seen

    def rule(self):
        turn = super().rule()
        if not self.remembers and self.SHOWN <= self.clock < self.SHOWN + self.HIDDEN:
            return np.zeros_like(turn)
        return turn


def _unit(angle: np.ndarray) -> np.ndarray:
    return np.stack((np.cos(angle), np.sin(angle)), axis=1)
