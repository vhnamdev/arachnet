"""The behavior the brain is trained toward, as agreed for the first version.

No measurements of how C. salei chooses among these actions by sight were found, so the
order and every threshold here are design choices.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActionRules:
    max_prey_width_m: float = 0.30
    near_m: float = 0.60
    charge_m_s: float = 0.25
    min_certainty: float = 0.50

    def choose(
        self, *, distance_m: float, closing_m_s: float, width_m: float | None,
        in_view: bool, certainty: float,
    ) -> str:
        """Return the action for the chosen target. Safety comes before curiosity."""
        if closing_m_s >= self.charge_m_s:
            return "avoid"
        if width_m is not None and width_m > self.max_prey_width_m:
            return "avoid"
        if not in_view or certainty < self.min_certainty or width_m is None:
            return "look"
        return "approach" if distance_m > self.near_m else "wait"
