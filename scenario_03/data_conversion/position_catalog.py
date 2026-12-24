"""Extract and load the 32 physical starting positions used by scenario 03."""

import csv
import re
from pathlib import Path


POSITION_COLUMNS = tuple(
    (f"point_id_{i}", f"longitude_{i}", f"latitude_{i}") for i in range(1, 4)
)
_POINT_NUMBER = re.compile(r"^(?:P)?(\d+)$", re.IGNORECASE)


def _point_sort_key(point_id):
    match = _POINT_NUMBER.match(point_id.strip())
    return (int(match.group(1)), point_id) if match else (10**9, point_id)


def extract_positions(source_csv):
    """Return ``[{point_id, longitude, latitude}, ...]`` from source rows.

    Coordinates are taken from all three searcher columns and must agree for
    each point id. No position coordinate is hard-coded here.
    """
    source_csv = Path(source_csv)
    positions = {}
    required = {column for group in POSITION_COLUMNS for column in group}
    with source_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        missing = required - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"原始数据缺少位置字段：{sorted(missing)}")
        for line_number, row in enumerate(rows, 2):
            for id_column, lon_column, lat_column in POSITION_COLUMNS:
                point_id = (row[id_column] or "").strip()
                try:
                    coordinate = (float(row[lon_column]), float(row[lat_column]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"第 {line_number} 行位置坐标无效：{point_id}") from exc
                if point_id in positions and positions[point_id] != coordinate:
                    raise ValueError(f"位置 {point_id} 的经纬度不一致")
                positions[point_id] = coordinate
    if len(positions) != 32:
        raise ValueError(f"原始数据应提取32个位置点，实际为 {len(positions)} 个")
    return [
        {"point_id": point_id, "longitude": coordinate[0], "latitude": coordinate[1]}
        for point_id, coordinate in sorted(positions.items(), key=lambda item: _point_sort_key(item[0]))
    ]


def write_catalog(path, positions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["point_id", "longitude", "latitude"])
        writer.writeheader()
        writer.writerows(positions)


def load_catalog(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"point_id", "longitude", "latitude"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("position_catalog.csv 缺少必要字段")
    positions = [
        {
            "point_id": row["point_id"],
            "longitude": float(row["longitude"]),
            "latitude": float(row["latitude"]),
        }
        for row in rows
    ]
    if len(positions) != len({row["point_id"] for row in positions}):
        raise ValueError("position_catalog.csv 存在重复 point_id")
    return positions

