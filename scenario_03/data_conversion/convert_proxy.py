"""Convert scene-4 proxy results into scenario-03's complete state space."""

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path

from .position_catalog import extract_positions, write_catalog


STATE_FIELDS = (
    "i1", "i2", "i3",
    "point_id_1", "longitude_1", "latitude_1",
    "point_id_2", "longitude_2", "latitude_2",
    "point_id_3", "longitude_3", "latitude_3",
    "is_valid", "label",
)


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def convert(source_csv, output_dir, scenario_root=None):
    source_csv = Path(source_csv)
    output_dir = Path(output_dir)
    scenario_root = Path(scenario_root) if scenario_root else output_dir.parents[1]
    output_dir.mkdir(parents=True, exist_ok=True)
    positions = extract_positions(source_csv)
    by_id = {row["point_id"]: row for row in positions}
    source_rows = {}
    with source_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ids = tuple(row[f"point_id_{i}"] for i in range(1, 4))
            if ids in source_rows:
                raise ValueError(f"原始数据存在重复合法状态：{ids}")
            if any(point_id not in by_id for point_id in ids):
                raise ValueError(f"原始状态引用了未知位置：{ids}")
            if len(set(ids)) != 3:
                raise ValueError(f"原始数据存在搜索体重叠状态：{ids}")
            label = row.get("result", "").strip()
            if label not in {"0", "1"}:
                raise ValueError(f"状态 {ids} 的 result 不是0/1")
            source_rows[ids] = int(label)

    expected_valid = math.factorial(32) // math.factorial(29)
    if len(source_rows) != expected_valid:
        raise ValueError(
            f"原始代理合法数据应为 {expected_valid} 行，实际为 {len(source_rows)} 行；停止转换"
        )
    expected_ids = set(product((row["point_id"] for row in positions), repeat=3))
    expected_ids = {ids for ids in expected_ids if len(set(ids)) == 3}
    if set(source_rows) != expected_ids:
        missing = len(expected_ids - set(source_rows))
        extra = len(set(source_rows) - expected_ids)
        raise ValueError(f"原始代理状态映射不完整：缺失{missing}，额外{extra}；停止转换")

    catalog_path = output_dir / "position_catalog.csv"
    decision_path = output_dir / "decision_space.csv"
    write_catalog(catalog_path, positions)
    with decision_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STATE_FIELDS)
        writer.writeheader()
        for indices in product(range(32), repeat=3):
            ids = tuple(positions[index]["point_id"] for index in indices)
            valid = len(set(ids)) == 3
            row = {"i1": indices[0], "i2": indices[1], "i3": indices[2], "is_valid": int(valid)}
            for searcher, index in enumerate(indices, 1):
                position = positions[index]
                row.update(
                    {
                        f"point_id_{searcher}": position["point_id"],
                        f"longitude_{searcher}": position["longitude"],
                        f"latitude_{searcher}": position["latitude"],
                    }
                )
            row["label"] = source_rows[ids] if valid else ""
            writer.writerow(row)

    longitudes = [row["longitude"] for row in positions]
    latitudes = [row["latitude"] for row in positions]
    config = {
        "scenario_id": 3,
        "dimension": 6,
        "num_searchers": 3,
        "num_positions": 32,
        "state_representation": [
            "longitude_1", "latitude_1", "longitude_2", "latitude_2",
            "longitude_3", "latitude_3",
        ],
        "internal_state": ["point_index_1", "point_index_2", "point_index_3"],
        "target_label": 0,
        "valid_rule": "三个搜索体位置不得重叠",
        "position_catalog_path": str(catalog_path.relative_to(scenario_root)),
        "decision_space_path": str(decision_path.relative_to(scenario_root)),
        "normalization": {
            "longitude_min": min(longitudes), "longitude_max": max(longitudes),
            "latitude_min": min(latitudes), "latitude_max": max(latitudes),
        },
        "grid": {"total_states": 32**3, "valid_states": expected_valid, "invalid_states": 32**3 - expected_valid},
    }
    configs = scenario_root / "assets" / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    _write_json(configs / "decision_space_config.json", config)
    _write_json(
        configs / "search_config.json",
        {
            "target_label": 0,
            "seed": 42,
            "max_steps": 100,
            "model_path": "models/scenario_03_dqn.pt",
            "decision_space_path": str(decision_path.relative_to(scenario_root)),
            "decision_space_config_path": str((configs / "decision_space_config.json").relative_to(scenario_root)),
        },
    )
    labels = {0: sum(value == 0 for value in source_rows.values()), 1: sum(value == 1 for value in source_rows.values())}
    report = {
        "source": str(source_csv),
        "total_states": 32**3,
        "valid_states": expected_valid,
        "invalid_states": 32**3 - expected_valid,
        "valid_label_0": labels[0],
        "valid_label_1": labels[1],
        "source_rows_mapped": len(source_rows),
    }
    _write_json(output_dir / "conversion_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source_csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario-root", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(convert(args.source_csv, args.output_dir, args.scenario_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

