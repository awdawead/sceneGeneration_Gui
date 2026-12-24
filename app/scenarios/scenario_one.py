"""Independent decision grid backed by a fixed, read-only evaluation table."""

import json
from functools import lru_cache
from pathlib import Path

from app.core.models import ScenarioConfig
from app.core.decision_grid import DecisionGrid
from app.services.csv_dataset import CsvGridDataset, load_csv_dataset
from app.services.scenario_labels import scenario_name, scenario_title
from .base import BaseScenario

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_suffix(".json")


@lru_cache(maxsize=1)
def data_settings():
    # Keep the GUI and both workers on the same source for this session.
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取 {CONFIG_PATH}：{exc}") from exc
    if not isinstance(cfg, dict) or cfg.get("speed_unit") not in ("kn", "m/s"):
        raise ValueError(f"{CONFIG_PATH} 的 speed_unit 必须为 kn 或 m/s")
    path = cfg.get("csv_path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"{CONFIG_PATH} 缺少有效的 csv_path")
    return (PROJECT_ROOT / path).resolve(), cfg["speed_unit"]


def dataset_grid(dataset):
    for name, axis in (("释放时间", dataset.axis_a), ("速度", dataset.axis_b)):
        if len(axis) < 2:
            raise ValueError(f"{name}至少需要两个不同的取值")
    grid = DecisionGrid(dataset.axis_a, dataset.axis_b)
    try:
        rebuilt = DecisionGrid.from_parameters(grid.parameters)
    except ValueError as exc:
        raise ValueError(f"CSV 必须为等间隔规则网格：{exc}") from exc
    if rebuilt != grid:
        raise ValueError("CSV 释放时间或速度间隔不一致，无法生成对应网格")
    return grid


def load_truth(path: Path | None = None) -> CsvGridDataset:
    dataset = load_csv_dataset(data_settings()[0] if path is None else path)
    if dataset.scenario_id != 1:
        raise ValueError("评价数据不属于场景1")
    return dataset


class ScenarioOne(BaseScenario):
    def __init__(self) -> None:
        path, self.speed_unit = data_settings()
        self.dataset = load_truth(path)
        self.decision_grid = dataset_grid(self.dataset)
        super().__init__(ScenarioConfig(
            1, scenario_name(1), scenario_title(1, "强化学习与种子填充"),
            **self.decision_grid.parameters,
        ))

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
