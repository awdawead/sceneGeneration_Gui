"""Legal decision-space domain for scenario 03; no DQN implementation."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "assets/configs/decision_space_config.json"
SEARCH_CONFIG = ROOT / "assets/configs/search_config.json"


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
        return len(state) == 3 and all(0 <= index < len(self.positions) for index in state) and len(set(state)) == 3

    def state_to_coordinates(self, state):
        if not self.is_valid_state(state):
            raise ValueError("状态非法或搜索体位置重叠")
        return tuple(
            value
            for index in state
            for value in (self.positions[index]["longitude"], self.positions[index]["latitude"])
        )

    def state_to_position_ids(self, state):
        if not self.is_valid_state(state):
            raise ValueError("状态非法或搜索体位置重叠")
        return tuple(self.positions[index]["point_id"] for index in state)

    def state_from_position_ids(self, point_ids):
        ids = tuple(point_ids)
        if len(ids) != 3 or any(point_id not in self._id_to_index for point_id in ids):
            raise ValueError("未知位置ID")
        state = tuple(self._id_to_index[point_id] for point_id in ids)
        if not self.is_valid_state(state):
            raise ValueError("位置ID存在重叠")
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

