"""Parse one real-simulation result CSV and classify its success."""

from __future__ import annotations

import csv
import math
from pathlib import Path


ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")


def _read_rows(path, encoding, time_column, target_column):
    with Path(path).open("r", encoding=encoding, newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or ())
        missing = [field for field in (time_column, target_column) if field not in fields]
        if missing:
            raise ValueError(f"缺少字段：{', '.join(missing)}")
        return list(reader)


def parse_result(path, criteria):
    """Return a classification audit record for one result file.

    A file is successful only when every configured target appears at or before
    the configured time limit. Targets may appear on different rows.
    """
    time_column = criteria["time_column"]
    target_column = criteria["target_name_column"]
    limit = float(criteria["time_limit_seconds"])
    required = list(criteria["required_targets"])
    last_error = None
    rows = None
    for encoding in ENCODINGS:
        try:
            rows = _read_rows(path, encoding, time_column, target_column)
            break
        except (UnicodeDecodeError, UnicodeError) as exc:
            last_error = exc
    if rows is None:
        raise ValueError(f"无法识别文件编码：{Path(path).name}：{last_error}")

    seen = {target: None for target in required}
    max_time = None
    for row_number, row in enumerate(rows, 2):
        try:
            time_value = float(str(row[time_column]).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {row_number} 行仿真时间不是数字") from exc
        if not math.isfinite(time_value):
            raise ValueError(f"第 {row_number} 行仿真时间不是有限数字")
        max_time = time_value if max_time is None else max(max_time, time_value)
        if time_value <= limit:
            target_name = str(row[target_column]).strip()
            if target_name in seen and seen[target_name] is None:
                seen[target_name] = time_value
    missing = [target for target, first in seen.items() if first is None]
    success = not missing
    if success:
        reason = f"{limit:g}s 内已出现全部目标"
        status = "success"
    elif not rows:
        reason = "CSV 没有仿真记录"
        status = "failed"
    else:
        reason = f"{limit:g}s 内缺少：{'、'.join(missing)}"
        status = "failed"
    return {
        "binary_result": int(success),
        "target_seen": {target: first is not None for target, first in seen.items()},
        "target_first_time": seen,
        "max_time": max_time,
        "reason": reason,
        "status": status,
    }

