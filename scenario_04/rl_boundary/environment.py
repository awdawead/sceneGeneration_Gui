"""Discrete, index-based environment backed by the shared decision space."""
import csv
import json
import math
import random
from pathlib import Path

from ..paths import ASSET_ROOT as ROOT, search_inputs


class BoundaryEnvironment:
    def __init__(self, data_path=None, config_path=None, *, seed=None):
        if data_path is None or config_path is None:
            paths = search_inputs()
            data_path = paths["decision_space"] if data_path is None else data_path
            config_path = paths["space_config"] if config_path is None else config_path
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.dimension = config["dimension"]
        self.shape = tuple(config["shape"])
        self.num_states = config["num_states"]
        self.num_actions = 2 * self.dimension
        self.target_label = config["target_label"]
        self.variables = tuple(config["variables"])
        self._columns = tuple(item["source_column"] for item in self.variables)
        self._axes = tuple(tuple(item["values"]) for item in self.variables)
        if (self.dimension < 1 or len(self.shape) != self.dimension
                or tuple(map(len, self._axes)) != self.shape or not all(self.shape)
                or self.num_states != math.prod(self.shape)
                or config["num_actions"] != self.num_actions
                or self.target_label not in (0, 1)
                or len(set(self._columns)) != self.dimension):
            raise ValueError("Inconsistent decision-space configuration")
        self._labels = {}
        self._rng = random.Random(seed)
        index_fields = [f"i{k}" for k in range(1, self.dimension + 1)]
        with Path(data_path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {*index_fields, *self._columns, "label", "is_valid"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("Decision-space CSV lacks required columns")
            for row in reader:
                try:
                    state = tuple(int(row[key]) for key in index_fields)
                    valid = row["is_valid"]
                    if (not self.contains_state(state) or state in self._labels
                            or valid not in ("0", "1")):
                        raise ValueError("Invalid or repeated state")
                    if any(float(row[key]) != expected
                           for key, expected in self.get_physical_values(state).items()):
                        raise ValueError("Coordinates do not match configured axes")
                    label = int(row["label"]) if valid == "1" else None
                    if valid == "1" and label not in (0, 1):
                        raise ValueError("Invalid label")
                    self._labels[state] = label
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"Invalid decision-space row {reader.line_num}: {exc}") from exc
        if len(self._labels) != self.num_states:
            raise ValueError("Decision-space CSV does not cover the configured grid")
        self.valid_states = tuple(sorted(state for state, label in self._labels.items()
                                         if label is not None))
        if not self.valid_states:
            raise ValueError("No valid initial states")

    def contains_state(self, state):
        return (len(state) == self.dimension
                and all(type(i) is int and 0 <= i < n for i, n in zip(state, self.shape)))

    def is_valid_state(self, state):
        return self.contains_state(state) and self._labels.get(tuple(state)) is not None

    def reset(self):
        return self._rng.choice(self.valid_states)

    def get_label(self, state):
        if not self.is_valid_state(state):
            raise ValueError(f"Invalid state: {state}")
        return self._labels[tuple(state)]

    def get_normalized_state(self, state):
        if not self.contains_state(state):
            raise ValueError(f"Out-of-grid state: {state}")
        return tuple(i / (n - 1) if n > 1 else 0.0 for i, n in zip(state, self.shape))

    def get_physical_values(self, state):
        if not self.contains_state(state):
            raise ValueError(f"Out-of-grid state: {state}")
        return {key: axis[i] for key, axis, i in zip(self._columns, self._axes, state)}

    def decode_action(self, action):
        if type(action) is not int or not 0 <= action < self.num_actions:
            raise ValueError(f"Invalid action: {action}")
        return action // 2, 1 if action % 2 else -1

    def _candidate(self, state, action):
        axis, direction = self.decode_action(action)
        state = tuple(state)
        return state[:axis] + (state[axis] + direction,) + state[axis + 1:]

    def next_state(self, state, action):
        if not self.is_valid_state(state):
            raise ValueError(f"Invalid state: {state}")
        candidate = self._candidate(state, action)
        if not self.is_valid_state(candidate):
            raise ValueError(f"Action {action} is masked at {state}")
        return candidate

    def get_action_mask(self, state):
        if not self.is_valid_state(state):
            return (False,) * self.num_actions
        return tuple(self.is_valid_state(self._candidate(state, action))
                     for action in range(self.num_actions))

    def get_valid_actions(self, state):
        return tuple(action for action, allowed in enumerate(self.get_action_mask(state)) if allowed)

    def get_neighbors(self, state):
        return tuple(self._candidate(state, action) for action in self.get_valid_actions(state))

    def is_boundary(self, state):
        if not self.is_valid_state(state):
            return False
        label = self.get_label(state)
        return any(self.get_label(neighbor) != label for neighbor in self.get_neighbors(state))

    def is_target_boundary(self, state):
        return self.is_boundary(state) and self.get_label(state) == self.target_label
