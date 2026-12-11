from __future__ import annotations

from abc import ABC, abstractmethod
import math

from app.core.models import ScenarioConfig


class BaseScenario(ABC):
    def __init__(self, config: ScenarioConfig) -> None:
        self.config = config

    @abstractmethod
    def target(self, a: float, b: float) -> float:
        """Return a normalized target value for a decision-variable pair."""

    def grid_points(self) -> list[tuple[float, float]]:
        """Return the initialized Cartesian grid used by all demo algorithms."""
        a_values = grid_axis(self.config.a_min, self.config.a_max, self.config.a_step)
        b_values = grid_axis(self.config.b_min, self.config.b_max, self.config.b_step)
        return [(a, b) for a in a_values for b in b_values]


def grid_axis(minimum: float, maximum: float, step: float) -> list[float]:
    """Build inclusive grid coordinates without introducing continuous samples."""
    if step <= 0:
        raise ValueError("网格间隔必须大于 0")
    if maximum < minimum:
        raise ValueError("网格最大值不能小于最小值")
    count = math.floor((maximum - minimum) / step + 1e-9)
    return [round(minimum + index * step, 10) for index in range(count + 1)]

