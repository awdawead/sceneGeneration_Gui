from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CsvGridDataset:
    """Exhaustive black-box lookup table for one scenario grid."""

    scenario_id: int
    axis_a: tuple[float, ...]
    axis_b: tuple[float, ...]
    values: dict[tuple[float, float], int]
    path: Path

    def query(self, a: float, b: float) -> int:
        """Look up a binary result by decision-variable coordinates."""
        key = (round(float(a), 10), round(float(b), 10))
        try:
            return self.values[key]
        except KeyError as exc:
            raise KeyError(f"CSV 中不存在网格点 (a={a}, b={b})：{self.path}") from exc

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.axis_a), len(self.axis_b)


def load_csv_dataset(path: str | Path) -> CsvGridDataset:
    path = Path(path)
    values: dict[tuple[float, float], int] = {}
    axis_a: set[float] = set()
    axis_b: set[float] = set()
    scenario_id: int | None = None
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"scenario_id", "a", "b", "binary_result"}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError(f"{path.name} 缺少字段：{sorted(required)}")
        for row in reader:
            if any(not (row[key] or "").strip() for key in required):
                raise ValueError(f"{path.name} 第 {reader.line_num} 行缺少必要字段值")
            current_id = int(row["scenario_id"])
            if scenario_id is None:
                scenario_id = current_id
            elif scenario_id != current_id:
                raise ValueError(f"{path.name} 包含多个 scenario_id")
            a, b = round(float(row["a"]), 10), round(float(row["b"]), 10)
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"{path.name} 的决策变量必须是有限数值")
            if row["binary_result"].strip() not in ("0", "1"):
                raise ValueError(f"{path.name} 的 binary_result 只能为 0 或 1")
            result = int(row["binary_result"])
            if (a, b) in values:
                raise ValueError(f"{path.name} 存在重复决策变量：{a}, {b}")
            values[(a, b)] = result
            axis_a.add(a); axis_b.add(b)
    if scenario_id is None or not values:
        raise ValueError(f"{path.name} 不能为空")
    if len(values) != len(axis_a) * len(axis_b):
        raise ValueError(f"{path.name} 缺少网格节点，必须是完整的笛卡尔网格真值表")
    return CsvGridDataset(scenario_id, tuple(sorted(axis_a)), tuple(sorted(axis_b)), values, path)
