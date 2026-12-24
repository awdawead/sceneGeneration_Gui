"""Standard grid, topology and counted black-box reads."""

from copy import deepcopy
import csv
import hashlib
import json
import math
from collections import deque
from decimal import Decimal
from pathlib import Path

from app.services.scenario_labels import variable_label

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "assets/configs/search_config.json"
FILL = ROOT / "assets/configs/seed_filling_config.json"
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def grid(path, raw=False, report=None):
    report = {} if report is None else report
    cells = {}
    report.update(duplicate_nodes=0, invalid_rows=0, missing_grid_nodes=0)
    bits = {"0": 0, "1": 1}
    if raw:
        bits.update(true=1, false=0)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if raw:
            fields = set(rows.fieldnames or ())
            x, y, result = (
                ("trap_lon", "trap_lat", "success")
                if {"trap_lon", "trap_lat"}.issubset(fields)
                else ("x_m", "y_m", "success")
            )
        else:
            x, y, result = ("x", "y", "binary_result")
        required = {x, y, result, "feasible"}
        if not raw:
            required.add("scenario_id")
        if not required.issubset(rows.fieldnames or []) or len(set(rows.fieldnames)) != len(
            rows.fieldnames
        ):
            raise ValueError(f"缺少必要列或列名重复：{required}")
        for row in rows:
            try:
                if None in row or any(row[k] is None for k in required):
                    raise ValueError("列数不匹配")
                if not raw:
                    scenario_id = row["scenario_id"].strip()
                    if not scenario_id or not scenario_id.isdigit():
                        raise ValueError("scenario_id 必须为非负整数")
                point = float(row[x]), float(row[y])
                if not all(map(math.isfinite, point)):
                    raise ValueError("坐标必须有限")
                valid = bits[row["feasible"].strip().lower()]
                label = row[result].strip().lower()
                if (
                    not valid
                    and label not in ("", "none")
                    and not (raw and label in ("false", "0"))
                ):
                    raise ValueError("不可行节点标签应为空")
                value = bits[label] if valid else None
            except (ValueError, KeyError) as exc:
                report["invalid_rows"] += 1
                report.setdefault("first_error", f"第 {rows.line_num} 行：{exc}")
                continue
            if point in cells:
                report["duplicate_nodes"] += 1
            cells[point] = value
    axes = [sorted({p[i] for p in cells}) for i in range(2)]
    nx, ny = map(len, axes)
    count = list(cells.values())
    stats = dict(
        total_nodes=nx * ny,
        feasible_nodes=len(cells) - count.count(None),
        infeasible_nodes=count.count(None),
        label_0_nodes=count.count(0),
        label_1_nodes=count.count(1),
    )
    report.update(stats, axis_x_count=nx, axis_y_count=ny, missing_grid_nodes=nx * ny - len(cells))
    if report["invalid_rows"] or report["duplicate_nodes"] or report["missing_grid_nodes"]:
        raise ValueError(f"数据无效：{report}")
    if not stats["feasible_nodes"]:
        raise ValueError("没有可行节点")
    dims = []
    geo_coordinates = raw and x == "trap_lon" or any(90 < abs(value) <= 180 for value in axes[0])
    for name, axis in zip("xy", axes):
        values = list(map(lambda a: Decimal(str(a)), axis))
        geographic = geo_coordinates
        if len(values) < 2 or (
            not geographic
            and len({b - a for a, b in zip(values, values[1:])}) != 1
        ):
            raise ValueError(f"{name} 轴须包含至少两个等间隔取值")
        dims.append(dict(
            name=name,
            display_name=("经度" if name == "x" else "纬度") if geographic
            else "决策变量" + name.upper(),
            unit="°" if geographic else "m",
            values=axis,
        ))
    info = dict(
        scenario_id=2, dimensions=dims, grid_shape=[nx, ny], default_target_label=0, **stats
    )
    if raw and x == "trap_lon":
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            raw_rows = list(csv.DictReader(stream))
        info["model_axes"] = [
            sorted({float(row[field]) for row in raw_rows})
            for field in ("x_m", "y_m")
        ]
    return cells, info


class Domain:
    def __init__(self, config=CONFIG, data=None, metadata=None):
        self.cfg = read(config)
        path = Path(data) if data else ROOT / self.cfg["decision_space_path"]
        cells, self.info = grid(path)
        meta = metadata or (
            path.with_name("decision_space_config.json")
            if data
            else ROOT / self.cfg["decision_space_config_path"]
        )
        declared = read(meta)
        # Axis captions are deployment metadata, independent of grid validation.
        if not isinstance(declared, dict) or not isinstance(declared.get("dimensions"), list):
            raise ValueError("缺少有效的坐标轴配置")
        for axis, supplied in zip(self.info["dimensions"], declared["dimensions"]):
            if not isinstance(supplied, dict):
                raise ValueError("坐标轴配置必须为对象")
            for key in ("display_name", "unit"):
                value = supplied.get(key, axis[key])
                if not isinstance(value, str):
                    raise ValueError(f"坐标轴 {key} 必须为文本")
                axis[key] = supplied[key] = value
        for key, axis in zip(("x", "y"), self.info["dimensions"]):
            axis["display_name"] = variable_label(2, key, axis["display_name"])
        declared_grid = dict(declared)
        declared_grid.pop("model_axes", None)
        declared_grid.pop("coordinate_type", None)
        if declared_grid != self.info:
            raise ValueError("标准 CSV 与 JSON 不一致，请重新转换")
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.axes = [d["values"] for d in self.info["dimensions"]]
        self.model_axes = declared.get("model_axes", self.axes)
        self.shape = tuple(self.info["grid_shape"])
        self._labels = {
            (i, j): cells[x, y]
            for i, x in enumerate(self.axes[0])
            for j, y in enumerate(self.axes[1])
            if cells[x, y] is not None
        }
        geo = path.with_name("geographic_axes.json")
        self.geographic = geo.exists() and not all(
            d.get("unit") == "°" for d in declared["dimensions"]
        )
        self.display_axes = self.axes
        if self.geographic:
            mapping = read(geo)
            axes = mapping["axes"]
            if (
                mapping["sha256"] != self.sha
                or len(axes) != 2
                or any(
                    len(a) != size or not all(map(math.isfinite, a)) or a != sorted(set(a))
                    for a, size in zip(axes, self.shape)
                )
            ):
                raise ValueError("经纬度映射与当前网格不一致")
            self.display_axes = axes
        self._build_graph()

    def subset(self, selections):
        """Reindex an exact subgrid; keep model coordinates in the source units."""
        if all(list(indices) == list(range(size)) for indices, size in zip(selections, self.shape)):
            return self
        sub = object.__new__(Domain)
        sub.cfg, sub.info, sub.geographic = self.cfg, deepcopy(self.info), self.geographic
        sub.model_axes = [
            [axis[i] for i in indices]
            for axis, indices in zip(self.model_axes, selections)
        ]
        sub.axes, sub.display_axes = [
            [[axis[i] for i in indices] for axis, indices in zip(axes, selections)]
            for axes in (self.axes, self.display_axes)
        ]
        sub.shape = tuple(map(len, sub.axes))
        sub._labels = {
            (i, j): self._labels[x, y]
            for i, x in enumerate(selections[0])
            for j, y in enumerate(selections[1])
            if (x, y) in self.mask
        }
        if not sub._labels:
            raise ValueError("当前取值范围内没有可行节点")
        for dim, axis in zip(sub.info["dimensions"], sub.axes):
            dim["values"] = axis
        n = len(sub._labels)
        size = math.prod(sub.shape)
        ones = sum(sub._labels.values())
        sub.info.update(
            grid_shape=list(sub.shape),
            total_nodes=size,
            feasible_nodes=n,
            infeasible_nodes=size - n,
            label_0_nodes=n - ones,
            label_1_nodes=ones,
        )
        sub.sha = hashlib.sha256((self.sha + json.dumps(sub.axes)).encode()).hexdigest()
        sub._build_graph()
        return sub

    def _build_graph(self):
        self.valid = tuple(self._labels)
        self.mask = frozenset(self.valid)
        self.graph = {
            p: tuple(
                (p[0] + a, p[1] + b) for a, b in DIRECTIONS if (p[0] + a, p[1] + b) in self.mask
            )
            for p in self.valid
        }
        self.component = {}
        for p in self.valid:
            if p not in self.component:
                self.component[p] = p
                queue = deque([p])
                while queue:
                    for q in self.graph[queue.popleft()]:
                        if q not in self.component:
                            self.component[q] = p
                            queue.append(q)
        self.near = [
            p
            for p in self.valid
            if any(
                0 <= p[0] + a < self.shape[0]
                and 0 <= p[1] + b < self.shape[1]
                and (p[0] + a, p[1] + b) not in self.mask
                for a, b in DIRECTIONS
            )
        ]

    def node(self, p, label):
        i, j = p
        return dict(index=p, x=self.axes[0][i], y=self.axes[1][j], binary_result=label)

    def path(self, start, end):
        if self.component[start] != self.component[end]:
            raise ValueError("端点不连通")
        queue, prev = deque([start]), {start: None}
        while end not in prev:
            p = queue.popleft()
            for q in self.graph[p]:
                if q not in prev:
                    prev[q] = p
                    queue.append(q)
        route = []
        while end is not None:
            route.append(end)
            end = prev[end]
        return route[::-1]


class CallCounts:
    """Count first evaluations in RL-then-fill order, independent of stage budgets."""
    def __init__(self):
        self.nodes = set()
        self.rl = 0

    def add(self, event, rl):
        key = tuple(event["index"])
        if key not in self.nodes:
            self.nodes.add(key)
            if rl:
                self.rl += 1
        return len(self.nodes)

    def summary(self, valid):
        total = len(self.nodes)
        if total > valid:
            raise ValueError(f"调用统计异常：唯一节点 {total} 超过有效场景 {valid}")
        return dict(actual_queries=total, total_unique_calls=total,
                    rl_unique_calls=self.rl, fill_new_calls=total-self.rl,
                    efficiency=(valid-total)/valid if valid else None)


class Oracle:
    def __init__(self, domain):
        self.d, self.cache, self.events = domain, {}, []
        self.invalid = self.hits = 0

    def query(self, p, source, *, known=None):
        if p not in self.d.mask:
            self.invalid += 1
            raise ValueError(f"非法查询 {p}")
        if p in self.cache:
            self.hits += 1
            return self.cache[p]
        label = self.cache[p] = known[p] if known is not None and p in known else self.d._labels[p]
        self.events.append(dict(self.d.node(p, label), source=source, query=len(self.cache)))
        return label
