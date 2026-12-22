from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class DirectionDecision:
    action: Literal["forward", "turn_left", "turn_right", "backward", "stop"]
    clearance_m: float | None


class DirectionSelector:
    """Choose a steering intent from the distances reported by vision."""

    def __init__(self, *, min_clearance_m: float = 0.8):
        if not isfinite(min_clearance_m) or min_clearance_m <= 0:
            raise ValueError("min_clearance_m must be finite and positive")
        self.min_clearance_m = min_clearance_m

    def decide(self, perception: dict) -> DirectionDecision:
        lidar = perception.get("lidar", {}).get("direction_distances_m", {})
        depth = perception.get("depth", {}).get("region_distances_m", {})

        front = self._usable_distance(lidar.get("front"))
        center_depth = self._usable_distance(depth.get("center"))
        # Camera depth can restrict forward clearance but cannot establish it alone.
        if front is not None:
            if center_depth is not None:
                front = min(front, center_depth)
            if front >= self.min_clearance_m:
                return DirectionDecision("forward", front)

        left = self._usable_distance(lidar.get("front_left"))
        right = self._usable_distance(lidar.get("front_right"))
        if left is not None and left >= self.min_clearance_m:
            if right is None or left >= right:
                return DirectionDecision("turn_left", left)
        if right is not None and right >= self.min_clearance_m:
            return DirectionDecision("turn_right", right)

        rear = self._usable_distance(lidar.get("rear"))
        if rear is not None and rear >= self.min_clearance_m:
            return DirectionDecision("backward", rear)

        return DirectionDecision("stop", None)

    @staticmethod
    def _usable_distance(distance: float | None) -> float | None:
        if distance is None or not isfinite(distance) or distance <= 0:
            return None
        return distance
