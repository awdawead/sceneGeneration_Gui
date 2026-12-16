"""Convert completed simulation CSV files into the shared decision-space format."""
import argparse
import csv
import json
import math
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path
from uuid import uuid4

if __name__ == "__main__" and not __package__:
    # An IDE can run this file directly, without setting the package context.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "scenario_04.preprocessing"

from .generate_decision_space_config import analyze
from .preprocess_data import write_csv, write_json
from .validate_decision_space import validate
from ..paths import CONVERSION_CONFIG, OUTPUT_ROOT, read_json, resolve_path
from ..rl_boundary.environment import BoundaryEnvironment

PHYSICAL = ("source_level_db", "source_speed_knot", "source_lon", "source_lat", "waypoint_lon")
INDEX = ("i1", "i2", "i3", "i4", "i5")


def decimal_number(value):
    try:
        result = Decimal(value.strip())
    except (InvalidOperation, AttributeError) as exc:
        raise ValueError(f"invalid numeric value: {value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"non-finite numeric value: {value!r}")
    return result


def parse_filename(path, mapping):
    parts = path.stem.rsplit("_", 5)
    if len(parts) != 6 or not parts[0].strip():
        raise ValueError("filename must end with five underscore-separated numeric fields")
    task, speed, waypoint, lon, lat, distance = parts
    values = [decimal_number(x) for x in (speed, waypoint, lon, lat, distance)]
    distance_key = str(values[4].normalize())
    if distance_key not in mapping:
        distance_key = str(int(values[4])) if values[4] == int(values[4]) else distance_key
    if distance_key not in mapping:
        raise ValueError(f"unsupported detection distance: {distance}")
    return task, float(mapping[distance_key]), float(values[0]), float(values[2]), float(values[3]), float(values[1]), values[4]


def read_events(path, column, keyword, encodings, excluded_phrases=()):
    last = None
    for encoding in encodings:
        try:
            with path.open(encoding=encoding, newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                fields = [(x or "").strip().lstrip("\ufeff") for x in (reader.fieldnames or [])]
                if column not in fields:
                    raise ValueError(f"missing event column: {column}")
                actual = fields.index(column)
                found = False
                rows = 0
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError(f"wrong field count at line {reader.line_num}")
                    key = reader.fieldnames[actual]
                    event = row[key]
                    found |= keyword in event and not any(phrase in event for phrase in excluded_phrases)
                    rows += 1
                if not rows:
                    raise ValueError("empty event file")
                return int(found), encoding, rows
        except UnicodeDecodeError as exc:
            last = exc
            continue
        except (csv.Error, OSError, ValueError) as exc:
            last = exc
            break
    raise ValueError(str(last) if last else "unable to read event file")


def convert(config, input_dir=None, output_dir=None):
    cfg = config
    if input_dir is None and not cfg.get("input_dir"):
        raise ValueError("请配置 input_dir，或通过 --input-dir 指定仿真文件目录")
    source = Path(input_dir).expanduser().resolve() if input_dir is not None else resolve_path(cfg["input_dir"])
    if not source.is_dir():
        raise ValueError(f"input directory does not exist: {source}")
    if output_dir is not None:
        output = Path(output_dir).expanduser().resolve()
    else:
        output = resolve_path(cfg["output_dir"]) if cfg.get("output_dir") else OUTPUT_ROOT / "simulation_data"
    keyword = cfg.get("success_keyword", "过靶")
    excluded = cfg.get("excluded_event_phrases", ["未过靶", "没有过靶", "未能过靶", "未成功过靶"])
    if not isinstance(keyword, str) or not keyword.strip() or not isinstance(excluded, list) or any(
            not isinstance(item, str) or not item.strip() for item in excluded):
        raise ValueError("请检查成功关键词和排除短语")
    run = output / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    files = sorted(source.rglob("*.csv") if cfg.get("recursive") else source.glob("*.csv"))
    mapping = {str(decimal_number(k).normalize()): float(v) for k, v in cfg["detection_distance_mapping"].items()}
    if not mapping or not all(math.isfinite(level) for level in mapping.values()):
        raise ValueError("探测距离映射应包含有限数值")
    records, errors, names = {}, [], set()
    mapping_rows = []
    for path in files:
        try:
            task, level, speed, lon, lat, waypoint, distance = parse_filename(path, mapping)
            if cfg.get("task_name_filter") and task != cfg["task_name_filter"]:
                continue
            names.add(task)
            label, encoding, event_rows = read_events(
                path, cfg.get("event_content_column", "事件内容"), keyword,
                cfg.get("encodings", ["utf-8-sig", "utf-8", "gb18030"]), excluded)
            key = (level, speed, lon, lat, waypoint)
            if key in records:
                errors.append({"file": str(path), "error": "duplicate parameter combination"})
                if records[key]["label"] != label:
                    errors.append({"file": str(path), "error": "label conflict"})
                continue
            records[key] = {"label": label, "file": str(path), "encoding": encoding, "distance": float(distance), "task": task, "event_rows": event_rows}
        except (OSError, ValueError) as exc:
            errors.append({"file": str(path), "error": str(exc)})
    if len(names) > 1:
        errors.append({"file": "", "error": f"multiple task names: {sorted(names)}"})
    if not records:
        errors.append({"file": "", "error": "no valid simulation records"})
    expected_distances = {float(x) for x in cfg.get("expected_detection_distances", [])}
    found_distances = {item["distance"] for item in records.values()}
    if expected_distances and expected_distances.difference(found_distances):
        errors.append({"file": "", "error": "missing expected detection distances: " + str(sorted(expected_distances - found_distances))})
    axes = [sorted({key[k] for key in records}) for k in range(5)]
    expected = math.prod(map(len, axes))
    missing_count = expected - len(records)
    if missing_count:
        errors.append({"file": "", "error": f"missing combinations: {missing_count}"})
    report = {"input_dir": str(source), "files_scanned": len(files), "records": len(records),
              "task_names": sorted(names), "shape": [len(x) for x in axes],
              "expected_states": expected, "missing_count": missing_count,
              "error_count": len(errors), "conversion_passed": False}
    write_json(run / "conversion_report.json", report)
    write_csv(run / "conversion_errors.csv", ["file", "error"], ((x.get("file", ""), x["error"]) for x in errors))
    write_csv(run / "missing_states.csv", PHYSICAL, (key for key in product(*axes) if key not in records))
    if errors:
        return run, report
    index_by_value = [{value: i for i, value in enumerate(axis)} for axis in axes]
    for index, key in enumerate(sorted(records), 1):
        item = records[key]
        state = tuple(positions[value] for positions, value in zip(index_by_value, key))
        mapping_rows.append([index, *state, *key, 1, item["label"], item["file"], item["encoding"], item["distance"]])
    header = ["scenario_id", *INDEX, *PHYSICAL, "is_valid", "label"]
    write_csv(run / "decision_space.csv", header, (row[:len(header)] for row in mapping_rows))
    write_csv(run / "scenario_mapping.csv", ["scenario_id", *INDEX, *PHYSICAL, "is_valid", "label", "source_file", "encoding", "detection_distance"], mapping_rows)
    generation = {"input_file": str(run / "decision_space.csv"), "target_label": 1, "dimension": None, "num_rows": 0, "num_states": None, "num_actions": None, "duplicate_index_count": 0, "missing_state_count": None, "invalid_count": 0, "label_0_count": 0, "label_1_count": 0, "generation_passed": False, "warnings": []}
    space = analyze(run / "decision_space.csv", 1, generation)
    write_json(run / "decision_space_config.json", space)
    generation["generation_passed"] = True
    write_json(run / "generation_report.json", generation)
    validation = validate(run / "decision_space.csv", run / "decision_space_config.json", run / "ground_truth_boundary.csv", run / "validation_report.json")
    if not validation:
        report["conversion_passed"] = False
        write_json(run / "conversion_report.json", report)
        return run, report
    env = BoundaryEnvironment(run / "decision_space.csv", run / "decision_space_config.json")
    report.update(conversion_passed=True, validation_passed=True, label_0_count=sum(env.get_label(s) == 0 for s in env.valid_states), label_1_count=sum(env.get_label(s) == 1 for s in env.valid_states))
    write_json(run / "conversion_report.json", report)
    return run, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONVERSION_CONFIG)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        run, report = convert(read_json(args.config), args.input_dir, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"仿真数据转换失败：{exc}\n")
    print(json.dumps({"run_dir": str(run), **report}, ensure_ascii=False, indent=2))
    return 0 if report.get("conversion_passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
