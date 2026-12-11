"""Generate a complete grid with exactly two disconnected label-1 regions."""

import csv
import hashlib
import json
import math
import shutil
from datetime import datetime
from decimal import Decimal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRUTH_PATH = PROJECT_ROOT / "data/scene_datasets/scenario_01.csv"
DEFAULT_GRID = dict(a_min=0.0, a_max=2700.0, a_step=20.0,
                    b_min=2.0, b_max=5.0, b_step=0.1)
MAX_GRID_POINTS = 100000


def axis_values(minimum: float, maximum: float, step: float) -> tuple[float, ...]:
    if not all(math.isfinite(v) for v in (minimum, maximum, step)):
        raise ValueError("范围和间隔必须为有限数值")
    if maximum <= minimum or step <= 0:
        raise ValueError("最大值必须大于最小值，间隔必须大于0")
    low, high, delta = (Decimal(str(v)) for v in (minimum, maximum, step))
    count = (high - low) / delta
    if count != count.to_integral_value():
        raise ValueError("最大值必须落在网格上，请使范围差值能够被间隔整除")
    if count >= MAX_GRID_POINTS:
        raise ValueError("网格过大，请增大间隔")
    return tuple(float(low + i * delta) for i in range(int(count) + 1))


def make_regions(rows: int, cols: int) -> set[tuple[int, int]]:
    total = rows * cols
    target = (total + 2) // 5  # nearest integer to total * 0.2
    if target < 2 or max(rows, cols) < 3:
        raise ValueError("网格太小，无法在约20%的节点上构造两个分离的连通区域")
    along_rows = rows >= cols
    length = rows if along_rows else cols
    gap = length // 2
    bands = (range(gap), range(gap + 1, length))
    selected = set()
    for index, band in enumerate(bands):
        quota = target // 2 + (target % 2 if index == 1 else 0)
        center = (band.start + band.stop - 1) // 2
        other_center = ((cols if along_rows else rows) - 1) // 2
        candidates = [(r, c) for r in range(rows) for c in range(cols)
                      if (r if along_rows else c) in band]
        if len(candidates) < quota:
            raise ValueError("当前网格不足以容纳两个分离区域，请调整范围或间隔")
        def distance(point):
            main, other = point if along_rows else (point[1], point[0])
            return (((main - center) / max(1, len(band))) ** 2
                    + ((other - other_center) / max(1, cols if along_rows else rows)) ** 2,
                    point[0], point[1])
        # Every selected point has a strictly closer four-neighbor toward the
        # integer center, so each ranked region is connected. The gap stays zero.
        candidates.sort(key=distance)
        selected.update(candidates[:quota])
    return selected


def generate_truth(grid: dict | None = None, path: Path = TRUTH_PATH, overwrite=False) -> dict:
    settings = dict(DEFAULT_GRID if grid is None else grid)
    a_values = axis_values(settings["a_min"], settings["a_max"], settings["a_step"])
    b_values = axis_values(settings["b_min"], settings["b_max"], settings["b_step"])
    total = len(a_values) * len(b_values)
    if total > MAX_GRID_POINTS:
        raise ValueError(f"网格最多支持{MAX_GRID_POINTS}个节点，请增大间隔")
    ones = make_regions(len(a_values), len(b_values))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = path.with_suffix(".metadata.json")
    if path.exists():
        if not overwrite:
            raise FileExistsError("评价数据已存在，覆盖时需要显式指定overwrite")
        backup = path.parent / "backups" / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        backup.mkdir(parents=True)
        shutil.copy2(path, backup / path.name)
        if manifest_path.exists():
            shutil.copy2(manifest_path, backup / manifest_path.name)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["scenario_id", "a", "b", "binary_result", "grid_row", "grid_col"])
        for row, a in enumerate(a_values):
            for col, b in enumerate(b_values):
                writer.writerow([1, f"{a:.10f}", f"{b:.10f}", int((row, col) in ones), row, col])
    metadata = {
        "source": "two_connected_regions", "grid": settings,
        "shape": [len(a_values), len(b_values)], "rows": total,
        "connected_components": 2, "ones": len(ones), "zeros": total - len(ones),
        "requested_ratio": 0.2, "actual_ratio": len(ones) / total,
        "rounding": "nearest integer number of grid nodes",
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata
