"""Convert real Scene 2 simulation CSVs into the standard decision-space data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from ..domain import ROOT
from .simulation_grid import build_real_grid, parse_filename, validate_real_config
from .simulation_result_parser import parse_result

DEFAULT_CONFIG = ROOT / "assets/configs/simulation_conversion_config.json"


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取配置文件 {path}: {exc}") from exc


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else base / path


def _run_directory(root):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha1(f"{stamp}:{Path(root)}".encode()).hexdigest()[:8]
    path = Path(root) / f"run_{stamp}_{digest}"
    suffix = 1
    while path.exists():
        path = Path(root) / f"run_{stamp}_{digest}_{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def _normalized(value):
    return round(float(value), 8)


def _axis_check(values, expected, minimum, maximum, name):
    axis = sorted({_normalized(value) for value in values})
    if len(axis) != expected:
        raise ValueError(f"{name}数量异常：{len(axis)}，期望 {expected}")
    if abs(axis[0] - minimum) > 1e-7 or abs(axis[-1] - maximum) > 1e-7:
        raise ValueError(f"{name}范围异常：{axis[0]}~{axis[-1]}，期望 {minimum}~{maximum}")
    return axis


def _audit_row(record, node, classification, criteria):
    targets = list(criteria["required_targets"])
    seen = classification["target_seen"]
    first = classification["target_first_time"]
    return {
        "file_name": record["file_name"], "longitude": record["longitude"], "latitude": record["latitude"],
        "ix": node["ix"], "iy": node["iy"], "binary_result": classification["binary_result"],
        "target1_seen": seen.get(targets[0], False),
        "target2_seen": seen.get(targets[1], False) if len(targets) > 1 else False,
        "target1_first_time_sec": first.get(targets[0]),
        "target2_first_time_sec": first.get(targets[1]) if len(targets) > 1 else None,
        "status": classification["status"], "reason": classification["reason"],
    }


def convert(config_path=DEFAULT_CONFIG, output_root=None):
    config_path = Path(config_path)
    config = _read_json(config_path)
    expected_nx, expected_ny, criteria, feasibility, circles = validate_real_config(config)
    base = ROOT.parent.parent
    simulation_dir = _resolve(config.get("simulation_csv_dir", ""), base)
    if not simulation_dir.is_dir():
        raise FileNotFoundError(f"仿真CSV目录不存在：{simulation_dir}")
    output_root = _resolve(output_root or config.get("output", {}).get("output_root", "scenario_02/data/simulation_processed"), base)
    output = _run_directory(output_root)
    report = {
        "config_used": config, "simulation_csv_dir": str(simulation_dir.resolve()),
        "expected_nx": expected_nx, "expected_ny": expected_ny, "expected_total": expected_nx * expected_ny,
        "observed_unique_longitude_count": 0, "observed_unique_latitude_count": 0, "observed_unique_node_count": 0,
        "longitude_min": None, "longitude_max": None, "latitude_min": None, "latitude_max": None,
        "csv_files_found": 0, "csv_files_parsed": 0, "csv_parse_errors": [],
        "duplicate_grid_nodes": [], "missing_grid_nodes": [], "label_0_count": 0, "label_1_count": 0,
        "internal_circle_1_count": 0, "internal_circle_2_count": 0, "internal_circle_union_count": 0,
        "feasible_count": 0, "infeasible_count": 0,
        "outer_boundary_already_applied": bool(feasibility.get("outer_boundary_already_applied", False)),
        "success_criteria": criteria, "infeasible_with_success_result": [],
        "warnings": [], "errors": [], "conversion_passed": False,
    }
    try:
        csv_files = sorted(simulation_dir.rglob("*.csv") if config.get("recursive", False) else simulation_dir.glob("*.csv"))
        report["csv_files_found"] = len(csv_files)
        records, longitudes, latitudes = {}, [], []
        for csv_file in csv_files:
            try:
                longitude, latitude = parse_filename(csv_file)
                key = (_normalized(longitude), _normalized(latitude))
                if key in records:
                    report["duplicate_grid_nodes"].append({"key": key, "files": [records[key]["file_name"], csv_file.name]})
                    continue
                records[key] = {"file_name": csv_file.name, "path": csv_file, "longitude": key[0], "latitude": key[1]}
                longitudes.append(key[0]); latitudes.append(key[1]); report["csv_files_parsed"] += 1
            except ValueError as exc:
                report["csv_parse_errors"].append({"file": csv_file.name, "reason": str(exc)})
        report["observed_unique_longitude_count"] = len(set(longitudes))
        report["observed_unique_latitude_count"] = len(set(latitudes))
        if longitudes:
            report["longitude_min"], report["longitude_max"] = min(longitudes), max(longitudes)
        if latitudes:
            report["latitude_min"], report["latitude_max"] = min(latitudes), max(latitudes)
        validation = config.get("validation", {})
        if report["csv_parse_errors"] and validation.get("fail_on_csv_parse_error", True):
            raise ValueError(f"存在无法解析的CSV文件：{len(report['csv_parse_errors'])} 个")
        grid_config = config["grid"]
        lon_axis = _axis_check(longitudes, expected_nx, grid_config["longitude_min"], grid_config["longitude_max"], "经度轴")
        lat_axis = _axis_check(latitudes, expected_ny, grid_config["latitude_min"], grid_config["latitude_max"], "纬度轴")
        nodes, local_x, local_y = build_real_grid(lon_axis, lat_axis, config)
        node_map = {(node["ix"], node["iy"]): node for node in nodes}
        for key, record in records.items():
            node = node_map[(lon_axis.index(key[0]), lat_axis.index(key[1]))]
            record["node"] = node
        expected_keys = {(lon, lat) for lon in lon_axis for lat in lat_axis}
        missing = sorted(expected_keys - set(records))
        report["missing_grid_nodes"] = [{"longitude": lon, "latitude": lat} for lon, lat in missing]
        report["observed_unique_node_count"] = len(records)
        if report["duplicate_grid_nodes"] and validation.get("fail_on_duplicate_node", True):
            raise ValueError(f"存在重复网格节点：{len(report['duplicate_grid_nodes'])} 个")
        if missing and validation.get("fail_on_missing_grid_node", True):
            raise ValueError(f"存在缺失网格节点：{len(missing)} 个")

        details = []
        for record in records.values():
            try:
                classification = parse_result(record["path"], criteria)
            except ValueError as exc:
                report["csv_parse_errors"].append({"file": record["file_name"], "reason": str(exc)})
                if validation.get("fail_on_csv_parse_error", True):
                    raise
                classification = {"binary_result": None, "target_seen": {}, "target_first_time": {}, "max_time": None, "reason": str(exc), "status": "parse_error"}
            node = record["node"]
            if node["feasible"]:
                node["binary_result"] = classification["binary_result"]
            elif classification.get("binary_result") == 1:
                report.setdefault("infeasible_with_success_result", []).append(node["scenario_id"])
            details.append(_audit_row(record, node, classification, criteria))

        feasible = [node for node in nodes if node["feasible"]]
        label_0 = sum(node["binary_result"] == 0 for node in feasible)
        label_1 = sum(node["binary_result"] == 1 for node in feasible)
        report.update({
            "total_nodes": len(nodes), "nx": len(lon_axis), "ny": len(lat_axis), "label_0_count": label_0,
            "label_1_count": label_1, "feasible_count": len(feasible), "infeasible_count": len(nodes) - len(feasible),
            "internal_circle_1_count": sum((node["east_m"] - circles[0]["local_x_m"]) ** 2 + (node["north_m"] - circles[0]["local_y_m"]) ** 2 <= circles[0]["radius_m"] ** 2 for node in nodes),
            "internal_circle_2_count": sum((node["east_m"] - circles[1]["local_x_m"]) ** 2 + (node["north_m"] - circles[1]["local_y_m"]) ** 2 <= circles[1]["radius_m"] ** 2 for node in nodes) if len(circles) > 1 else 0,
            "internal_circle_union_count": sum(not node["feasible"] for node in nodes),
        })
        metadata = {
            "scenario_id": 2, "coordinate_type": "longitude_latitude",
            "dimensions": [{"name": "x", "display_name": "经度", "unit": "°", "values": lon_axis}, {"name": "y", "display_name": "纬度", "unit": "°", "values": lat_axis}],
            "grid_shape": [len(lon_axis), len(lat_axis)], "default_target_label": 0, "total_nodes": len(nodes),
            "feasible_nodes": len(feasible), "infeasible_nodes": len(nodes) - len(feasible), "label_0_nodes": label_0, "label_1_nodes": label_1,
            "model_axes": [local_x, local_y],
        }
        with (output / "decision_space.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream); writer.writerow(["scenario_id", "x", "y", "feasible", "binary_result"])
            for node in nodes:
                writer.writerow([node["scenario_id"], node["x"], node["y"], int(node["feasible"]), node["binary_result"]])
        _write_json(output / "decision_space_config.json", metadata)
        with (output / "classification_details.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = list(details[0]) if details else ["file_name"]
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(details)
        report["conversion_passed"] = True
    except Exception as exc:
        report["errors"].append(str(exc))
        raise
    finally:
        _write_json(output / "conversion_report.json", report)
    return output, report


def main():
    parser = argparse.ArgumentParser(description="将场景2真实仿真CSV目录转换为标准数据")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG)); parser.add_argument("--output-root", default=None)
    args = parser.parse_args(); output, report = convert(args.config, args.output_root)
    print(json.dumps({"output": str(output), "report": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
