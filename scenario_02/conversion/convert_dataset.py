import argparse
import csv
import math
import hashlib
from pathlib import Path
from ..domain import ROOT, grid, save


def geographic_axes(source, dest):
    """Preserve original coordinates only if they define independent ordered axes."""
    dest = Path(dest)
    mapping = [{}, {}]
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"trap_lon", "trap_lat"}.issubset(rows.fieldnames or []):
            return
        for row in rows:
            for axis, key, field in zip(mapping, ("x_m", "y_m"), ("trap_lon", "trap_lat")):
                index, value = float(row[key]), float(row[field])
                if not math.isfinite(value) or axis.setdefault(index, value) != value:
                    raise ValueError(f"{field} 无法与 {key} 一一对应")
    _, info = grid(dest)
    axes = []
    for axis, dim in zip(mapping, info["dimensions"]):
        values = [axis[k] for k in dim["values"]]
        if values != sorted(set(values)):
            raise ValueError("经纬度轴必须严格递增")
        axes.append(values)
    save(
        dest.with_name("geographic_axes.json"),
        dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), axes=axes),
    )


def convert(source, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "decision_space.csv"
    meta = out / "decision_space_config.json"
    report = out / "conversion_report.json"
    if any(p.exists() for p in (dest, meta, report)):
        raise FileExistsError("请指定新的输出目录，禁止覆盖已有数据")
    status = dict(
        source_file=str(Path(source).resolve()),
        coordinate_type="longitude_latitude",
        conversion_passed=False,
        errors=[],
        warnings=[],
    )
    try:
        cells, info = grid(source, True, status)
        with dest.open("x", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scenario_id", "x", "y", "feasible", "binary_result"])
            for (x, y), v in sorted(cells.items()):
                writer.writerow([2, x, y, int(v is not None), v])
        comparable = dict(info)
        comparable.pop("model_axes", None)
        if grid(dest) != (cells, comparable):
            raise ValueError("转换前后不一致")
        # Keep the old model-input axis metadata while making lon/lat the public axes.
        _, raw_info = grid(source, True)
        if "model_axes" in raw_info:
            info["model_axes"] = raw_info["model_axes"]
        save(meta, info)
        status["conversion_passed"] = True
    except Exception as exc:
        status["errors"].append(str(exc))
        raise
    finally:
        save(report, status)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--out", default=ROOT / "data/processed")
    args = parser.parse_args()
    print(convert(args.source, args.out))
