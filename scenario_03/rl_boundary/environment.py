"""Six-dimensional DQN environment backed by scenario_03.domain."""

import json
import random
from pathlib import Path

from ..domain import CONFIG as SPACE_CONFIG, SEARCH_CONFIG, ScenarioThreeDomain


class ScenarioThreeEnvironment:
    ACTIONS = (
        "searcher1_-1", "searcher1_+1", "searcher2_-1",
        "searcher2_+1", "searcher3_-1", "searcher3_+1",
    )

    def __init__(self, data_path=None, config_path=SPACE_CONFIG, search_config_path=SEARCH_CONFIG, *,
                 seed=None, target_label=None, domain=None):
        self.domain = domain if domain is not None else ScenarioThreeDomain(
            config_path=config_path, decision_space_path=data_path
        )
        self.space_config = self.domain.config
        search_path = Path(search_config_path)
        search = json.loads(search_path.read_text(encoding="utf-8-sig")) if search_path.exists() else {}
        self.target_label = search.get("target_label", self.space_config.get("target_label", 0)) if target_label is None else target_label
        if self.target_label not in (0, 1):
            raise ValueError("target_label 必须为0或1")
        self.state_dim = 6
        self.num_actions = 6
        self._rng = random.Random(seed)
        normalization = self.space_config["normalization"]
        self._ranges = (
            (normalization["longitude_min"], normalization["longitude_max"]),
            (normalization["latitude_min"], normalization["latitude_max"]),
        ) * 3
        self.state = None

    @property
    def valid_states(self):
        return self.domain.valid_states

    def reset(self, state=None):
        self.state = tuple(state) if state is not None else self._rng.choice(self.valid_states)
        if not self.domain.is_valid_state(self.state) or self.state not in self.domain._valid_set:
            raise ValueError("reset 状态不是合法状态")
        return self.state

    def get_observation(self, state):
        values = self.domain.state_to_coordinates(state)
        normalized = []
        for value, (low, high) in zip(values, self._ranges):
            normalized.append((value - low) / (high - low) if high > low else 0.0)
        return tuple(float(value) for value in normalized)

    def get_normalized_state(self, state):
        return self.get_observation(state)

    def get_label(self, state):
        return self.domain.label(state)

    def get_physical_values(self, state):
        coordinates = self.domain.state_to_coordinates(state)
        return {
            f"longitude_{index}": coordinates[(index - 1) * 2]
            for index in range(1, 4)
        } | {
            f"latitude_{index}": coordinates[(index - 1) * 2 + 1]
            for index in range(1, 4)
        }

    def get_action_mask(self, state):
        return tuple(item["valid"] for item in self.domain.neighbor_actions(tuple(state)))

    def get_valid_actions(self, state):
        return tuple(index for index, valid in enumerate(self.get_action_mask(state)) if valid)

    def next_state(self, state, action):
        if type(action) is not int or not 0 <= action < self.num_actions:
            raise ValueError("动作必须是0到5")
        actions = self.domain.neighbor_actions(tuple(state))
        if not actions[action]["valid"]:
            raise ValueError("动作被掩码屏蔽")
        return tuple(actions[action]["state"])

    def boundary_pair(self, state):
        state = tuple(state)
        target = self.get_label(state)
        if target != self.target_label:
            return None
        for neighbor in self.domain.neighbors(state):
            if self.get_label(neighbor) != self.target_label:
                return state, tuple(neighbor)
        return None

    def is_target_boundary(self, state):
        return self.boundary_pair(state) is not None

    def step(self, action):
        if self.state is None:
            raise RuntimeError("请先 reset")
        mask = self.get_action_mask(self.state)
        if not mask[action]:
            return self.state, -2.0, False, {"invalid_action": True, "action_mask": mask}
        previous = self.state
        self.state = self.next_state(self.state, action)
        pair = self.boundary_pair(self.state)
        if pair:
            return self.state, 10.0, True, {"boundary_pair": pair, "action_mask": self.get_action_mask(self.state)}
        reward = -0.5 if self.state == previous else -0.05
        return self.state, reward, False, {"invalid_action": False, "action_mask": self.get_action_mask(self.state)}

