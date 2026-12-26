"""A fast 2D stand-in for the robot and one object, run as many copies in parallel.

Walking and turning speeds were measured from the MuJoCo robot. Sensor errors are about
as large as those measured by `experiments.brain_inputs`.
"""

import math
import os

import numpy as np

from interfaces.motor import COMMANDS
from interfaces.sensory import SensoryEncoder, encode_legs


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
_LEG_GAIN = 1.5  # as in encode_legs
# Assumed error of the motion felt through the legs. Not measured on a robot.
_LEG_ERROR = 0.10
_TOUCH_M = 0.32
_TOUCH_COST = 0.5
_SWITCH_COST = 0.05
# Small guides toward each skill. They stay well below the lesson's own reward, so a brain
# cannot live off them without solving the lesson.
_TURN_GUIDE = 0.2
_LOSS_COST = 0.5
_IDLE_COST = 0.2

# Every kind of reward and penalty, in the order of `Arena.kinds`. All lessons share the
# same guides, so no lesson teaches against another.
REWARD_KINDS = ("lesson", "touch", "switch", "turning", "losing", "idling")


class Arena:
    """Move the robot and the object. Each lesson adds its own scenes and reward."""

    decisions: int
    # Share of the last second that must succeed for a run to count as solved.
    steady: float
    # Only a lesson about making room still pays for the right answer while touching.
    pays_while_touching = False
    distance_m: tuple[float, float]
    speed_m_s: tuple[float, float]

    def __init__(self, copies: int, encoder: SensoryEncoder, seed: int):
        self.copies = copies
        self.encoder = encoder
        self._rng = np.random.default_rng(seed)
        # Separate, so the scenes stay the same as without legs.
        self._leg_rng = np.random.default_rng([seed, 1])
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
        self._walked = self._turned = np.zeros(count)
        self._turned_lately = np.zeros(count)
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
        turn = np.array([0, 0, 0, TURN_RAD_S, -TURN_RAD_S])[command] * scale * self._pace()
        before, was_seen, was_left = self.distance, self.in_view, np.sign(self.bearing)
        self.position = self.position + self.velocity * DECISION_S
        self.position[:, 0] -= walk
        cos, sin = np.cos(turn), np.sin(turn)
        for vector in (self.position, self.velocity):
            x, y = vector.T.copy()
            vector[:] = np.stack((cos * x + sin * y, cos * y - sin * x), axis=1)
        distance = np.linalg.norm(self.position, axis=1, keepdims=True)
        self.position *= np.maximum(1.0, _MIN_DISTANCE_M / np.maximum(distance, 1e-6))
        self._walked, self._turned = walk / DECISION_S, turn / DECISION_S
        self.kinds = self._judge(command, before, was_seen, was_left)
        self._last = command.copy()
        return self.observe(), self.kinds.sum(1)

    def _pace(self):
        """How fast each copy turns, compared with the measured speed."""
        return 1.0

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
            -_IDLE_COST * (was_seen & idle & (before > NEAR_M)),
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
        eyes = self.encoder.encode_arrays(**{k: v[:, None] for k, v in fields.items()})
        return {**eyes, "leg_input": self._feel_legs()}

    def _feel_legs(self) -> np.ndarray:
        """Return the drive from the legs, which misjudge every step a little."""
        slip = 1 + _LEG_ERROR * self._leg_rng.standard_normal((2, self.copies))
        if os.environ.get("LEGS") == "off":  # draft control: same size, silent legs
            slip = 0 * slip
        turned = self._turned * slip[1]
        drive = encode_legs(self._walked * slip[0], turned, self.encoder.leg_neurons)
        fade_s = float(os.environ.get("LEGSUM", 0))
        if fade_s:
            # Draft (Nam's idea): every second turning neuron adds up the turning it feels and
            # forgets it slowly. It is never told when the prey vanished; slips add up too.
            self._turned_lately = self._turned_lately * math.exp(-DECISION_S / fade_s)
            self._turned_lately = self._turned_lately + turned * DECISION_S
            share = np.stack((self._turned_lately, -self._turned_lately), -1) / math.pi
            pair = self.encoder.leg_neurons // 4
            drive[..., 1:pair:2] = _LEG_GAIN * np.clip(share, 0, 1)[..., None]
            drive[..., pair + 1:2 * pair:2] = _LEG_GAIN * np.clip(-share, 0, 1)[..., None]
        return drive


class TurnArena(Arena):
    """Lesson 1: get the object into the camera's view and keep it there."""

    decisions = 40
    steady = 1.0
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
    pays_while_touching = True
    distance_m = (1.1, 1.6)
    speed_m_s = (0.0, 0.02)

    _TOO_CLOSE_START_M, _NEAR_START_M = (0.31, 0.36), (0.44, 0.54)
    _APPROACH_M_S = (0.0, 0.08)
    # Below the first distance only backing off is right, above the second only standing still.
    _MAKE_ROOM_M = (0.35, 0.40)
    # Once an object was too close, backing off stays right until this safe distance.
    _SAFE_M = 0.50
    _BEARING_RAD = math.radians(20)

    def reset(self) -> dict[str, np.ndarray]:
        super().reset()
        rng, count = self._rng, self.copies
        self._making_room = np.zeros(count, dtype=bool)
        bearing = rng.uniform(-self._BEARING_RAD, self._BEARING_RAD, count)
        kind = rng.integers(0, 3, count)
        self.starts_far = kind == 2
        distance = np.choose(kind, [
            rng.uniform(*self._TOO_CLOSE_START_M, count),
            rng.uniform(*self._NEAR_START_M, count), self.distance])
        self.position = distance[:, None] * _unit(bearing)
        # Too close and near share one range of speeds, so only distance tells them apart.
        toward = bearing + math.pi + rng.uniform(-0.4, 0.4, count)
        speed = np.where(kind < 2, rng.uniform(*self._APPROACH_M_S, count),
                         np.linalg.norm(self.velocity, axis=1))
        self.velocity = speed[:, None] * _unit(toward)
        return self.observe()

    def _reward(self, command: np.ndarray, before: np.ndarray) -> np.ndarray:
        only_back, only_stop = self._MAKE_ROOM_M
        self._making_room = (before < only_stop) | (self._making_room & (before < self._SAFE_M))
        close = (((command == COMMANDS.index("backward")) & self._making_room)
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


class AvoidArena(Arena):
    """Tell a threat from prey by its width: make room for the wide one, stalk the small one.

    Both start at the same distances and come closer at the same speeds. The widths and the
    distances are assumptions, because no measurements for C. salei were found.
    """

    decisions = 16
    steady = 0.8
    pays_while_touching = True
    distance_m = (0.45, 0.95)
    speed_m_s = (0.0, 0.08)

    _PREY_WIDTH_M, _THREAT_WIDTH_M = (0.08, 0.22), (0.36, 0.60)
    # Walking up is right above the first distance, standing still below the second.
    _WAIT_M = (0.55, 0.65)
    # Backing off is right below the second distance, standing still above the first.
    _ROOM_M = (0.90, 1.00)
    _BEARING_RAD = math.radians(20)

    def reset(self) -> dict[str, np.ndarray]:
        super().reset()
        rng, count = self._rng, self.copies
        self._making_room = np.zeros(count, dtype=bool)
        self.threat = rng.random(count) < 0.5
        self.width = np.where(self.threat, rng.uniform(*self._THREAT_WIDTH_M, count),
                              rng.uniform(*self._PREY_WIDTH_M, count))
        bearing = rng.uniform(-self._BEARING_RAD, self._BEARING_RAD, count)
        self.position = rng.uniform(*self.distance_m, count)[:, None] * _unit(bearing)
        toward = bearing + math.pi + rng.uniform(-0.4, 0.4, count)
        self.velocity = np.linalg.norm(self.velocity, axis=1)[:, None] * _unit(toward)
        return self.observe()

    def _reward(self, command: np.ndarray, before: np.ndarray) -> np.ndarray:
        stop, forward, backward = (
            command == COMMANDS.index(name) for name in ("stop", "forward", "backward"))
        stalk = (forward & (before > self._WAIT_M[0])) | (stop & (before < self._WAIT_M[1]))
        if os.environ.get("SAME") == "on":
            # Draft: prey that is too close asks for the same answer as in `DistanceArena`.
            only_back, only_stop = DistanceArena._MAKE_ROOM_M
            self._making_room = (before < only_stop) | (
                self._making_room & (before < DistanceArena._SAFE_M))
            stalk = (stalk & (before > only_back)) | (backward & self._making_room)
        make_room = (backward & (before < self._ROOM_M[1])) | (stop & (before > self._ROOM_M[0]))
        self._right = np.where(self.threat, make_room, stalk)
        return self._right.astype(float)

    @property
    def succeeding(self) -> np.ndarray:
        return self._right

    def rule(self) -> np.ndarray:
        """Return the hand-written reference: back off from a threat, stalk prey."""
        stop, forward, backward = (
            COMMANDS.index(name) for name in ("stop", "forward", "backward"))
        make_room = np.where(self.distance < np.mean(self._ROOM_M), backward, stop)
        stalk = np.where(self.distance > np.mean(self._WAIT_M), forward, stop)
        if os.environ.get("SAME") == "on":
            stalk = np.where(self.distance < np.mean(DistanceArena._MAKE_ROOM_M), backward, stalk)
        return np.where(self.threat, make_room, stalk)


class AvoidPracticeArena(AvoidArena):
    """The avoid lesson as it is trained. Draft ROOM=far: half of the threats start at 0.9 to
    1.3 m. Threats scored in `AvoidArena` start nearer and come closer, so a brain hardly ever
    practices the moment to stop backing off."""

    _FAR_THREAT_M = (0.9, 1.3)

    def reset(self) -> dict[str, np.ndarray]:
        seen = super().reset()
        if os.environ.get("ROOM") != "far":
            return seen
        # A generator of its own, so all else in the scenes stays the same.
        rng = self._room_rng = getattr(self, "_room_rng", None) or np.random.default_rng(
            self._leg_rng.bit_generator.seed_seq.entropy + [3])
        far = self.threat & (rng.random(self.copies) < 0.5)
        distance = np.where(far, rng.uniform(*self._FAR_THREAT_M, self.copies), self.distance)
        self.position = self.position * (distance / self.distance)[:, None]
        return self.observe()


class LostPreyArena(Arena):
    """Turn to where the prey was last seen, after it has vanished from every sense.

    C. salei walks back to a lost fly from the memory of its own movements (Seyfarth et al.
    1982, doi 10.1007/BF00300103). Here only the turn is asked for.
    """

    decisions = 45
    steady = 1.0
    distance_m = (0.8, 1.4)
    speed_m_s = (0.0, 0.0)

    _SEEN_DECISIONS = 5
    _BEARING_RAD = (math.radians(45), math.radians(150))
    _FACING_RAD = math.radians(15)
    _stop_within_rad = _FACING_RAD

    def reset(self) -> dict[str, np.ndarray]:
        self._age = 0
        self._seen_for = np.full(self.copies, self._SEEN_DECISIONS)
        super().reset()
        rng, count = self._rng, self.copies
        bearing = rng.uniform(*self._BEARING_RAD, count) * rng.choice([-1, 1], count)
        self.position = self.distance[:, None] * _unit(bearing)
        return self.observe()

    @property
    def _shown(self) -> np.ndarray:
        return self._age < self._seen_for

    def step(self, command: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        self._age += 1
        self._bearing_before = self.bearing
        return super().step(command)

    def observe(self) -> dict[str, np.ndarray]:
        seen = self._shown[:, None, None]
        return {name: drive if name == "leg_input" else drive * seen
                for name, drive in super().observe().items()}

    def _reward(self, command: np.ndarray, before: np.ndarray) -> np.ndarray:
        if os.environ.get("DENSE") != "off":
            # Every turn that brings the prey closer to straight ahead is right as well.
            left, right = (command == COMMANDS.index(n) for n in ("turn_left", "turn_right"))
            away = np.abs(self._bearing_before) > self._stop_within_rad
            toward = np.where(self._bearing_before > 0, left, right)
            # AWAY: what a turn that takes the prey further from straight ahead costs. Without it,
            # turning back and forth beside the prey earns half of full marks forever.
            back = (left | right) & ~toward
            toward = toward - float(os.environ.get("AWAY", 0)) * back
            return np.where(away, toward, command == COMMANDS.index("stop")).astype(float)
        return self.succeeding.astype(float)

    @property
    def succeeding(self) -> np.ndarray:
        return np.abs(self.bearing) <= self._FACING_RAD

    def rule(self) -> np.ndarray:
        """Return the hand-written reference: keep turning until the prey is straight ahead."""
        side = np.where(
            self.bearing > 0, COMMANDS.index("turn_left"), COMMANDS.index("turn_right"))
        return np.where(np.abs(self.bearing) < math.radians(5), COMMANDS.index("stop"), side)


class LostPreyPracticeArena(LostPreyArena):
    """The lost prey as it is trained: in half of the runs it vanishes later, at any moment of
    the turn, so memories of every length are practiced. Scoring uses `LostPreyArena`."""

    def reset(self) -> dict[str, np.ndarray]:
        super().reset()
        # Draft AIM: practice pays for turning until the prey is this close to straight ahead.
        # At 15 degrees a brain has no reason to turn the last bit, and the smallest error of
        # its compass takes it over the edge. Success is still counted, and scored, at 15.
        self._stop_within_rad = math.radians(float(os.environ.get("AIM", 15)))
        if os.environ.get("ANGLES"):
            self._change_angles(os.environ["ANGLES"])
        later = self._rng.integers(self._SEEN_DECISIONS, self.decisions, self.copies)
        self._seen_for = np.where(self._rng.random(self.copies) < 0.5, later, self._SEEN_DECISIONS)
        if os.environ.get("BLINK") == "on":
            self._plan_blinks(self._rng)
        if os.environ.get("PACE"):
            self._plan_pace(os.environ["PACE"])
        return self.observe()

    # Draft PACE: a brain that waits a fixed time instead of counting its turn stops wrong.
    # "speed": every run turns at its own speed. "stall": also, in half of the runs, turning
    # gets stuck once for 0.6 to 1.6 s. The legs always feel the true turning. The fastest
    # speed stays below what the legs can report.
    _PACES, _STALL_STARTS, _STALL_LASTS = (0.65, 1.2), (5, 30), (3, 9)

    def _plan_pace(self, kind: str) -> None:
        if kind not in ("speed", "stall"):
            raise ValueError(f"unknown PACE: {kind}")
        # A generator of its own, so all else in the scenes stays the same.
        rng = self._pace_rng = getattr(self, "_pace_rng", None) or np.random.default_rng(
            self._leg_rng.bit_generator.seed_seq.entropy + [2])
        self._own_pace = rng.uniform(*self._PACES, self.copies)
        self._stall = np.zeros((2, self.copies))
        if kind == "stall":
            start = rng.integers(*self._STALL_STARTS, self.copies)
            lasts = rng.integers(*self._STALL_LASTS, self.copies)
            self._stall = np.stack((start, start + lasts * (rng.random(self.copies) < 0.5)))

    def _pace(self):
        if not hasattr(self, "_own_pace"):
            return 1.0
        # `step` has already counted the present decision.
        stuck = (self._stall[0] < self._age) & (self._age <= self._stall[1])
        return np.where(stuck, 0.0, self._own_pace)

    # Draft BLINK: in the runs where the prey stays longer it hides again and again for up to
    # 2.4 s and comes back, so the eyes show how far the brain's memory of it has drifted.
    _HIDDEN, _SHOWN = (3, 13), (1, 4)

    def _plan_blinks(self, rng) -> None:
        self._visible = np.arange(self.decisions + 1)[:, None] < self._seen_for
        for copy in np.flatnonzero(self._seen_for > self._SEEN_DECISIONS):
            start = self._SEEN_DECISIONS
            while start < self.decisions:
                hidden = start + rng.integers(*self._HIDDEN)
                self._visible[start:hidden, copy] = False
                self._visible[hidden:, copy] = True
                start = hidden + rng.integers(*self._SHOWN)

    @property
    def _shown(self) -> np.ndarray:
        plan = getattr(self, "_visible", None)
        return super()._shown if plan is None else plan[min(self._age, self.decisions)]

    def _change_angles(self, kind: str) -> None:
        """Draft: practice angles at which one fixed turn for every prey pays less.

        "behind": as when scored, but the largest angles come up most often.
        "wide": evenly from 20 to 170 degrees, so a fixed turn is also too long for some prey.
        """
        share = self._rng.random(self.copies)
        low, high = self._BEARING_RAD
        if kind == "behind":
            share = np.sqrt(share)
        elif kind == "wide":
            low, high = math.radians(20), math.radians(170)
        else:
            raise ValueError(f"unknown ANGLES: {kind}")
        bearing = np.sign(self.bearing) * (low + (high - low) * share)
        self.position = self.distance[:, None] * _unit(bearing)


class HuntArena(Arena):
    """Lesson 2: walk up to a small moving object, then stand still within reach of it.

    The reward pays for outcomes: a little for seeing the object, more for getting closer
    and most for waiting nearby. Backing off costs as much as coming closer earns.
    Bumping into the object costs more.
    """

    decisions = 80
    steady = 0.6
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


def _unit(angle: np.ndarray) -> np.ndarray:
    return np.stack((np.cos(angle), np.sin(angle)), axis=1)
