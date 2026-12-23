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


def _detect_csv_mode(fieldnames: list[str] | None) -> str:
    """
    Detect supported CSV layouts.

    Standard layout:
        scenario_id, a, b, binary_result

    Scenario-01 simulation layout:
        row, col, release_time_s, speed_mps, label
        (source_file / match_count may also exist but are optional)
    """
    fields = {name.strip() for name in (fieldnames or []) if name}

    standard_required = {"scenario_id", "a", "b", "binary_result"}
    scenario1_required = {"release_time_s", "speed_mps", "label"}

    if standard_required.issubset(fields):
        return "standard"
    if scenario1_required.issubset(fields):
        return "scenario1_sim"

    raise ValueError(
        "CSV 字段不兼容。"
        f" 当前字段：{sorted(fields)}；"
        "支持标准字段 scenario_id,a,b,binary_result，"
        "或场景1仿真字段 release_time_s,speed_mps,label。"
    )


def load_csv_dataset(path: str | Path) -> CsvGridDataset:
    """
    Load either the original standard evaluation CSV or Scenario-01
    simulation CSV without changing the public dataset interface.

    Scenario-01 simulation-field mapping:
        a             <- release_time_s
        b             <- speed_mps
        binary_result <- label
        scenario_id   <- 1
    """
    path = Path(path)
    values: dict[tuple[float, float], int] = {}
    axis_a: set[float] = set()
    axis_b: set[float] = set()
    scenario_id: int | None = None

    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        mode = _detect_csv_mode(reader.fieldnames)

        for row in reader:
            if mode == "standard":
                required = ("scenario_id", "a", "b", "binary_result")
                if any(not (row.get(key) or "").strip() for key in required):
                    raise ValueError(
                        f"{path.name} 第 {reader.line_num} 行缺少必要字段值"
                    )

                current_id = int(row["scenario_id"])
                a = round(float(row["a"]), 10)
                b = round(float(row["b"]), 10)
                result_text = row["binary_result"].strip()

            else:
                required = ("release_time_s", "speed_mps", "label")
                if any(not (row.get(key) or "").strip() for key in required):
                    raise ValueError(
                        f"{path.name} 第 {reader.line_num} 行缺少场景1仿真字段值"
                    )

                # Scenario 01 is fixed as scenario_id = 1.
                current_id = 1
                a = round(float(row["release_time_s"]), 10)
                b = round(float(row["speed_mps"]), 10)
                result_text = row["label"].strip()

            if scenario_id is None:
                scenario_id = current_id
            elif scenario_id != current_id:
                raise ValueError(f"{path.name} 包含多个 scenario_id")

            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError(f"{path.name} 的决策变量必须是有限数值")

            if result_text not in ("0", "1"):
                field_name = "binary_result" if mode == "standard" else "label"
                raise ValueError(
                    f"{path.name} 的 {field_name} 只能为 0 或 1"
                )

            result = int(result_text)

            if (a, b) in values:
                raise ValueError(
                    f"{path.name} 存在重复决策变量：{a}, {b}"
                )

            values[(a, b)] = result
            axis_a.add(a)
            axis_b.add(b)

    if scenario_id is None or not values:
        raise ValueError(f"{path.name} 不能为空")

    if len(values) != len(axis_a) * len(axis_b):
        raise ValueError(
            f"{path.name} 缺少网格节点，必须是完整的笛卡尔网格真值表"
        )

    return CsvGridDataset(
        scenario_id,
        tuple(sorted(axis_a)),
        tuple(sorted(axis_b)),
        values,
        path,
    )
