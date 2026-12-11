from __future__ import annotations

from .scenario_one import ScenarioOne
from .base import BaseScenario
from app.core.models import ScenarioConfig


class PendingScenario(BaseScenario):
    """Keep future scenario entries without assigning scenario 1's model."""

    def target(self, a: float, b: float) -> float:
        raise NotImplementedError("该场景尚未配置算法和评价接口")


def build_registry() -> dict[int, BaseScenario]:
    registry = {1: ScenarioOne()}
    for scenario_id in range(2, 6):
        registry[scenario_id] = PendingScenario(ScenarioConfig(
            scenario_id, f"场景{scenario_id}", "待配置", implemented=False,
        ))
    return registry
