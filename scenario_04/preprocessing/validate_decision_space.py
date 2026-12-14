"""Validate an N-dimensional decision space and export both boundary sides."""
import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from ..paths import OUTPUT_ROOT

if __package__:
    from .preprocess_data import ROOT, fields, number, write_csv, write_json
    from .generate_decision_space_config import state_label
else:
    from preprocess_data import ROOT, fields, number, write_csv, write_json
    from generate_decision_space_config import state_label


def validate(source, config_path, boundary_path, report_path):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dimension = config["dimension"]
    index_fields, value_fields = fields(dimension)
    physical_fields = [variable["source_column"] for variable in config["variables"]]
    axes = [list(map(number, variable["values"])) for variable in config["variables"]]
    shape = [len(axis) for axis in axes]
    expected = math.prod(shape)
    if (len(axes) != dimension or dimension < 1 or not all(shape)
            or any(axis != sorted(set(axis)) for axis in axes)
            or shape != config["shape"] or expected != config["num_states"]
            or config["num_actions"] != 2 * dimension or config["target_label"] not in (0, 1)
            or any(var["index"] != k or var["generic_name"] != value_fields[k]
                   or var["count"] != shape[k] for k, var in enumerate(config["variables"]))):
        raise ValueError("Decision-space configuration is inconsistent")
    index_counts, coordinate_counts, label_counts = Counter(), Counter(), Counter()
    labels = {}
    scenarios = {}
    invalid, row_count, infeasible = 0, 0, set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        reserved = {"scenario_id", "is_valid", "label"}
        if (len(header) != len(set(header)) or not reserved.issubset(header)
                or [k for k in header if k in index_fields] != index_fields
                or [k for k in header if k not in reserved and k not in index_fields] != physical_fields):
            raise ValueError("Missing, repeated or misordered decision-space columns")
        for row_count, row in enumerate(reader, 1):
            try:
                index = tuple(int(row[key]) for key in index_fields)
                if not all(0 <= i < n for i, n in zip(index, shape)):
                    raise ValueError("Index out of bounds")
                index_counts[index] += 1
                if None in row or None in row.values():
                    raise ValueError("Wrong field count")
                coordinates = tuple(number(row[key]) for key in physical_fields)
                label = state_label(row)
            except (ValueError, TypeError):
                invalid += 1
                continue
            coordinate_counts[coordinates] += 1
            if coordinates != tuple(axis[i] for axis, i in zip(axes, index)):
                invalid += 1
                continue
            if label is None:
                infeasible.add(index)
                continue
            labels[index] = label
            scenarios[index] = row["scenario_id"]
    label_counts.update(labels.values())
    missing = expected - len(index_counts)
    missing_samples = list(itertools.islice(
        (index for index in itertools.product(*(range(n) for n in shape)) if index not in index_counts),
        min(10, missing)))
    duplicates = sum(count - 1 for count in index_counts.values())
    physical_duplicates = sum(count - 1 for count in coordinate_counts.values())
    passed = bool(labels) and not (invalid or missing or duplicates or physical_duplicates) and row_count == expected
    boundary_counts = Counter()
    if passed:
        def boundary_rows():
            for index, label in sorted(labels.items()):
                if any(labels.get(index[:k] + (index[k] + step,) + index[k + 1:]) == 1 - label
                       for k in range(dimension) for step in (-1, 1)):
                    boundary_counts[label] += 1
                    yield (scenarios[index], *index, *(axis[i] for axis, i in zip(axes, index)),
                           1, label, f"{label}-side")

        write_csv(boundary_path, ["scenario_id", *index_fields, *physical_fields,
                                  "is_valid", "label", "boundary_side"], boundary_rows())
    report = {
        "data_file": str(source), "source_csv": config.get("source_csv"),
        "row_count": row_count, "dimension": dimension, "shape": shape,
        "expected_states": expected, "has_duplicates": bool(duplicates or physical_duplicates),
        "duplicate_index_rows": duplicates, "duplicate_parameter_rows": physical_duplicates,
        "invalid_rows": invalid, "has_missing": bool(missing), "missing_count": missing,
        "missing_examples": missing_samples,
        "label_counts": {str(k): label_counts[k] for k in (0, 1)},
        "valid_state_count": len(labels), "infeasible_state_count": len(infeasible),
        "label_ratios": {str(k): label_counts[k] / len(labels) if labels else 0 for k in (0, 1)},
        "variables": [{"dimension": k + 1, "count": len(axis), "min": axis[0],
                       "max": axis[-1], "values": axis} for k, axis in enumerate(axes)],
        "boundary_total": sum(boundary_counts.values()) if passed else None,
        "boundary_label_1": boundary_counts[1] if passed else None,
        "boundary_label_0": boundary_counts[0] if passed else None,
        "validation_passed": passed,
    }
    write_json(report_path, report)
    print(f"Grid {shape}: {row_count}/{expected} rows; labels {report['label_counts']}; "
          f"duplicates {duplicates}/{physical_duplicates}; missing {missing}; invalid {invalid}; "
          f"boundary {report['boundary_total']}; passed={passed}")
    if missing_samples:
        print(f"Missing examples: {missing_samples}")
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/decision_space.csv")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/decision_space_config.json")
    parser.add_argument("--boundary", type=Path, default=ROOT / "data/processed/ground_truth_boundary.csv")
    parser.add_argument("--report", type=Path, default=OUTPUT_ROOT / "data_validation_report.json")
    args = parser.parse_args()
    try:
        if len({p.resolve() for p in (args.input, args.config, args.boundary, args.report)}) != 4:
            raise ValueError("Validation inputs and outputs must use distinct paths")
        passed = validate(args.input, args.config, args.boundary, args.report)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"{exc}\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
