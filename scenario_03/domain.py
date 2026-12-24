"""Legal decision-space domain for scenario 03; no DQN implementation."""

import csv
import json
import math
from copy import copy
from pathlib import Path

from app.services.scenario_labels import entity_label


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "assets/configs/decision_space_config.json"
SEARCH_CONFIG = ROOT / "assets/configs/search_config.json"
COORDINATES = ("longitude", "latitude")
SEARCHER_NAME = entity_label(3, "searcher", "搜索者")
VARIABLE_NAMES = tuple(
    f"{SEARCHER_NAME}{i}{axis}(°)" for i in range(1, 4) for axis in ("经度", "纬度")
)


def _selected_values(values, setting, name):
    low, high, step = (setting[key] for key in ("minimum", "maximum", "step"))
    if not all(math.isfinite(value) for value in (low, high, step)) or high < low or step < 0:
        raise ValueError(f"{name}：请检查范围和间隔")
    if step == 0:
        return {value for value in values if low <= value <= high}
    span = (high - low) / step
    if span >= len(values) or abs(span - round(span)) > 1e-6:
        raise ValueError(f"{name}：间隔须整除范围，且只能选择已有位置的坐标")
    selected = set()
    for index in range(round(span) + 1):
        wanted = low + index * step
        match = min(values, key=lambda value: abs(value - wanted))
        if abs(match - wanted) > 1e-9 or match in selected:
            raise ValueError(f"{name}：{wanted:.12g} 没有对应的独立位置坐标")
        selected.add(match)
    return selected


class ScenarioThreeDomain:
    ACTIONS = (
        ("searcher1_-1", 0, -1), ("searcher1_+1", 0, 1),
        ("searcher2_-1", 1, -1), ("searcher2_+1", 1, 1),
        ("searcher3_-1", 2, -1), ("searcher3_+1", 2, 1),
    )

    def __init__(self, config_path=CONFIG, decision_space_path=None):
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.config.get("dimension") != 6 or self.config.get("num_positions", 0) < 3:
            raise ValueError("scenario_03 决策空间配置不匹配")
        scenario_root = self.config_path.parent.parent.parent
        path = Path(decision_space_path) if decision_space_path else scenario_root / self.config["decision_space_path"]
        if not path.is_absolute():
            path = scenario_root / path
        catalog_path = scenario_root / self.config["position_catalog_path"]
        self.positions = self._load_catalog(catalog_path)
        self.position_indices = (tuple(range(len(self.positions))),) * 3
        if len(self.positions) != self.config["num_positions"]:
            raise ValueError("位置目录与配置数量不一致")
        self.state_labels = {}
        self.valid_states = []
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                state = tuple(int(row[f"i{i}"]) for i in range(1, 4))
                valid = row["is_valid"] == "1"
                if valid and not self.is_valid_state(state):
                    raise ValueError(f"越界或重叠状态：{state}")
                if valid:
                    if row["label"] not in {"0", "1"}:
                        raise ValueError(f"合法状态缺少有效标签：{state}")
                    self.valid_states.append(state)
                    self.state_labels[state] = int(row["label"])
                elif row["label"].strip():
                    raise ValueError(f"非法状态不允许存在标签：{state}")
        if not self.valid_states:
            raise ValueError("没有可供搜索的有效场景，请检查转换报告")
        self.valid_states = tuple(self.valid_states)
        self._valid_set = frozenset(self.valid_states)
        self._id_to_index = {row["point_id"]: index for index, row in enumerate(self.positions)}
        self._coordinate_to_index = {
            (row["longitude"], row["latitude"]): index for index, row in enumerate(self.positions)
        }

    def default_ranges(self):
        return [
            {
                "minimum": min(point[key] for point in self.positions),
                "maximum": max(point[key] for point in self.positions),
                "step": 0,
            }
            for _ in range(3) for key in COORDINATES
        ]

    def restricted(self, ranges):
        if len(ranges) != 6:
            raise ValueError(f"需要三个{SEARCHER_NAME}的六个坐标范围")
        indices = []
        for axis_index in range(3):
            selected = set(self.position_indices[axis_index])
            for coord_index, key in enumerate(COORDINATES):
                row = 2 * axis_index + coord_index
                allowed = _selected_values(
                    {point[key] for point in self.positions},
                    ranges[row],
                    VARIABLE_NAMES[row],
                )
                selected.intersection_update(
                    index for index, point in enumerate(self.positions)
                    if point[key] in allowed
                )
            if not selected:
                raise ValueError(f"{SEARCHER_NAME}{axis_index + 1}：当前范围内没有配对位置")
            indices.append(tuple(sorted(selected)))
        view = copy(self)
        view.position_indices = tuple(indices)
        view.valid_states = tuple(
            state for state in self.valid_states if view.is_valid_state(state)
        )
        if not view.valid_states:
            raise ValueError(f"当前取值域没有三个{SEARCHER_NAME}位置互不重叠的场景")
        view._valid_set = frozenset(view.valid_states)
        view.state_labels = {state: self.state_labels[state] for state in view.valid_states}
        return view

    @staticmethod
    def _load_catalog(path):
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return [
            {"point_id": row["point_id"], "longitude": float(row["longitude"]), "latitude": float(row["latitude"])}
            for row in rows
        ]

    def is_valid_state(self, state):
        state = tuple(state)
        return (
            len(state) == 3 and len(set(state)) == 3
            and all(index in axis for index, axis in zip(state, self.position_indices))
        )

    def state_to_coordinates(self, state):
        if not self.is_valid_state(state):
            raise ValueError(f"状态非法或{SEARCHER_NAME}位置重叠")
        return tuple(
            value
            for index in state
            for value in (self.positions[index]["longitude"], self.positions[index]["latitude"])
        )

    def state_to_position_ids(self, state):
        if not self.is_valid_state(state):
            raise ValueError(f"状态非法或{SEARCHER_NAME}位置重叠")
        return tuple(self.positions[index]["point_id"] for index in state)

    def state_from_position_ids(self, point_ids):
        ids = tuple(point_ids)
        if len(ids) != 3 or any(point_id not in self._id_to_index for point_id in ids):
            raise ValueError("未知位置编号")
        state = tuple(self._id_to_index[point_id] for point_id in ids)
        if not self.is_valid_state(state):
            raise ValueError("位置编号存在重叠")
        return state

    def state_from_coordinates(self, coordinates):
        values = tuple(float(value) for value in coordinates)
        if len(values) != 6:
            raise ValueError("需要6个经纬度值")
        ids = []
        for offset in range(0, 6, 2):
            candidates = [
                index for index, row in enumerate(self.positions)
                if abs(row["longitude"] - values[offset]) <= 1e-9
                and abs(row["latitude"] - values[offset + 1]) <= 1e-9
            ]
            if len(candidates) != 1:
                raise ValueError("经纬度不对应唯一位置点")
            ids.append(self.positions[candidates[0]]["point_id"])
        return self.state_from_position_ids(ids)

    def label(self, state):
        state = tuple(state)
        if not self.is_valid_state(state) or state not in self._valid_set:
            raise ValueError("非法状态不可查询 label")
        return self.state_labels[state]

    def neighbor_actions(self, state):
        state = tuple(state)
        if not self.is_valid_state(state) or state not in self._valid_set:
            raise ValueError("邻域起点必须是合法状态")
        result = []
        for action, searcher, delta in self.ACTIONS:
            candidate = list(state)
            candidate[searcher] += delta
            candidate = tuple(candidate)
            result.append({"action": action, "state": candidate if self.is_valid_state(candidate) else None, "valid": self.is_valid_state(candidate) and candidate in self._valid_set})
        return tuple(result)

    def neighbors(self, state):
        return tuple(item["state"] for item in self.neighbor_actions(state) if item["valid"])

