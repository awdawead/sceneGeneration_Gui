"""Convert a sweep CSV into a discrete decision space."""
import argparse
import csv
import json
import math
from pathlib import Path

from ..paths import ASSET_ROOT as ROOT
COLUMNS = ("source_level_db", "source_speed_knot", "source_lon", "source_lat", "waypoint_lon")


def number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Non-finite coordinate")
    return value


def fields(dimension):
    return ([f"i{k}" for k in range(1, dimension + 1)],
            [f"x{k}" for k in range(1, dimension + 1)])


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def preprocess(source, output, config_path, target_label):
    records = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set((*COLUMNS, "success")) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
        for ordinal, row in enumerate(reader, 1):
            try:
                coordinates = tuple(number(row[key]) for key in COLUMNS)
                label = {"true": 1, "false": 0}[row["success"].strip().lower()]
            except (ValueError, TypeError, AttributeError, KeyError) as exc:
                raise ValueError(f"Invalid coordinates or success at CSV line {reader.line_num}") from exc
            records.append((row.get("scenario_id") or ordinal, coordinates, label))
    if not records:
        raise ValueError("Sweep contains no data rows")
    dimension = len(COLUMNS)
    index_fields, value_fields = fields(dimension)
    axes = [sorted({coordinates[k] for _, coordinates, _ in records}) for k in range(dimension)]
    indices = [{value: i for i, value in enumerate(axis)} for axis in axes]
    shape = [len(axis) for axis in axes]
    source_reference = source.resolve()
    if source_reference.is_relative_to(ROOT):
        source_reference = source_reference.relative_to(ROOT)
    config = {
        "task_id": "interference_boundary_search", "dimension": dimension, "shape": shape,
        "num_states": math.prod(shape), "num_actions": 2 * dimension, "target_label": target_label,
        "label_definition": {"0": "success == False", "1": "success == True"},
        "variables": [{"index": k, "generic_name": value_fields[k], "source_column": name,
                       "values": axes[k], "count": shape[k]} for k, name in enumerate(COLUMNS)],
        "source_csv": source_reference.as_posix(),
    }
    write_csv(output, ["scenario_id", *index_fields, *COLUMNS, "is_valid", "label"],
              ((scenario, *(index[value] for index, value in zip(indices, coordinates)),
                *coordinates, 1, label) for scenario, coordinates, label in records))
    write_json(config_path, config)
    print(f"{len(records)} rows; grid {shape}; expected {config['num_states']} states")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/sweep_results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/decision_space.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/decision_space_config.json")
    parser.add_argument("--target-label", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    try:
        preprocess(args.input, args.output, args.config, args.target_label)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
