"""Independent decision grid backed by a fixed, read-only evaluation table."""

from pathlib import Path

from app.core.models import ScenarioConfig
from app.core.decision_grid import DEFAULT_GRID, DecisionGrid, axis_values
from app.services.csv_dataset import CsvGridDataset, load_csv_dataset
from .base import BaseScenario, grid_axis

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRUTH_PATH = PROJECT_ROOT / "data/scene_datasets/scenario_01.csv"
A_VALUES = tuple(grid_axis(0, 2700, 20))
B_VALUES = tuple(grid_axis(2, 5, 0.1))


def load_truth(path: Path = TRUTH_PATH) -> CsvGridDataset:
    dataset = load_csv_dataset(path)
    if dataset.scenario_id != 1:
        raise ValueError("评价数据不属于场景1")
    return dataset


class ScenarioOne(BaseScenario):
    def __init__(self) -> None:
        super().__init__(ScenarioConfig(
            1, "场景1", "强化学习与种子填充",
            **DEFAULT_GRID,
        ))
        self.dataset = load_truth()
        self.decision_grid = DecisionGrid.from_parameters()

    def configure_grid(self, grid: dict) -> bool:
        new_grid = DecisionGrid.from_parameters(grid)
        if new_grid == self.decision_grid:
            return False
        self.decision_grid = new_grid
        for name, value in new_grid.parameters.items():
            setattr(self.config, name, value)
        return True

    def grid_points(self):
        return list(self.decision_grid.points)

    def validate_evaluation_domain(self):
        self.decision_grid.require_evaluation_points(self.dataset.values)

    def target(self, a: float, b: float) -> float:
        if not self.decision_grid.contains(a, b):
            raise ValueError("该决策变量不在当前网格中")
        return float(self.dataset.query(a, b))
