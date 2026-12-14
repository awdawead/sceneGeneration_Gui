"""Generate a decision-space configuration from an indexed standard CSV."""
import argparse
import csv
import math
import re
from pathlib import Path
from ..paths import BASELINE_DIR, OUTPUT_ROOT

if __package__:
    from .preprocess_data import ROOT, fields, number, write_json
else:
    from preprocess_data import ROOT, fields, number, write_json


def state_label(row):
    """None denotes a declared constraint, never an unobserved or missing row."""
    flag, value = row["is_valid"], row["label"]
    if flag == "0" and value in ("", "0", "1"):
        return None
    if flag == "1" and value in ("0", "1"):
        return int(value)
    raise ValueError(f"Invalid is_valid={flag!r} or label={value!r}")


def analyze(source, target, report):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        required = {"scenario_id", "is_valid", "label"}
        if len(set(header)) != len(header) or any(not name.strip() for name in header):
            raise ValueError("Duplicate or empty column name")
        if not required.issubset(header):
            raise ValueError(f"Missing columns: {sorted(required.difference(header))}")
        indices = [name for name in header if re.fullmatch(r"i[0-9]+", name)]
        dim = len(indices)
        expected, generic = fields(dim)
        if not dim or indices != expected:
            raise ValueError("Expected consecutive index columns i1 ... iN in order")
        columns = [name for name in header if name not in required and name not in indices]
        if len(columns) != dim:
            raise ValueError(f"Expected {dim} physical variables, got {len(columns)}")
        report.update(dimension=dim, num_actions=2 * dim)
        axes = [{} for _ in indices]
        seen = set()
        valid = set()
        for row in reader:
            report["num_rows"] += 1
            try:
                if None in row or None in row.values():
                    raise ValueError("Wrong field count")
                label = state_label(row)
                state = tuple(int(row[key]) for key in indices)
                if min(state) < 0:
                    raise ValueError("Negative index")
                for key, axis, i, col in zip(indices, axes, state, columns):
                    value = number(row[col])
                    if axis.setdefault(i, value) != value:
                        raise ValueError(f"{key}={i} maps to conflicting {col} values")
            except ValueError as exc:
                report["invalid_count"] += 1
                raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
            if state in seen:
                report["duplicate_index_count"] += 1
            seen.add(state)
            if label is not None and state not in valid:
                valid.add(state)
                report["label_" + row["label"] + "_count"] += 1
        if not seen:
            raise ValueError("Empty decision space")

    shape = [len(axis) for axis in axes]
    spans = [max(axis) + 1 for axis in axes]
    report.update(shape=shape, num_states=math.prod(shape), valid_state_count=len(valid),
                  infeasible_state_count=len(seen)-len(valid), missing_state_count=math.prod(spans)-len(seen),
                  expected_grid_size=math.prod(shape))
    errors = []
    if spans != shape:
        errors.append("Indices must be contiguous from zero")
    if report["duplicate_index_count"]:
        errors.append(f"Duplicate index rows: {report['duplicate_index_count']}")
    if report["missing_state_count"] or math.prod(shape) != report["num_rows"]:
        errors.append(f"Grid size mismatch; possible missing states or invalid combinations "
                      f"(missing={report['missing_state_count']})")
    if not valid:
        errors.append("No feasible states")
    if errors:
        raise ValueError("; ".join(errors))

    variables = []
    for k, (axis, col) in enumerate(zip(axes, columns)):
        values = [axis[i] for i in range(len(axis))]
        if len(set(values)) != len(values):
            raise ValueError(f"Distinct indices share physical values in {col}")
        if values != sorted(values):
            report["warnings"].append(f"{col}: preserved index order; existing validator requires ascending values")
        variables.append(dict(index=k, generic_name=generic[k], source_column=col,
                              values=values, count=len(values)))
    return dict(task_id="interference_boundary_search", dimension=dim, shape=shape,
                num_states=math.prod(shape), num_actions=2 * dim, target_label=target,
                label_definition={"0": "success == False", "1": "success == True"},
                variables=variables, source_csv=report["input_file"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/decision_space.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/decision_space_config.json")
    parser.add_argument("--target-label", type=int, choices=(0, 1), default=1)
    parser.add_argument("--report", type=Path, default=OUTPUT_ROOT / "decision_space_config_generation_report.json")
    args = parser.parse_args()
    source, output, log = (p.resolve() for p in (args.input, args.output, args.report))
    if len({source, output, log}) != 3 or any(
            p.suffix.lower() != ".json" or BASELINE_DIR in p.parents
            for p in (output, log)):
        parser.error("Use distinct paths and JSON outputs outside baseline_v1")
    name = source.relative_to(ROOT) if ROOT in source.parents else source
    report = dict(input_file=name.as_posix(), target_label=args.target_label, dimension=None,
                  shape=None, num_rows=0, num_states=None, num_actions=None, duplicate_index_count=0,
                  missing_state_count=None, invalid_count=0, label_0_count=0, label_1_count=0,
                  generation_passed=False, warnings=[])
    try:
        config = analyze(source, args.target_label, report)
        write_json(output, config)
    except (OSError, ValueError, csv.Error) as exc:
        report["error"] = str(exc)
        write_json(log, report)
        parser.exit(1, f"{exc}\n")
    report["generation_passed"] = True
    write_json(log, report)
    for warning in report["warnings"]:
        print("WARNING:", warning)
    print(f"Generated {output}: shape={config['shape']}, states={config['num_states']}; report={log}")


if __name__ == "__main__":
    main()
