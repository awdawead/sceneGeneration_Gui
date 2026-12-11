"""Gymnasium adapter for query-only UUV boundary localization."""

from collections import deque
from dataclasses import dataclass
import math

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .uuv_map_loader import UUVMap
from .uuv_query_env import Position, UUVQueryEnv
from ..experiments.non_rl_baselines.run_non_rl_baselines import midpoint


@dataclass(frozen=True)
class UUVRLConfig:
    oracle_budget: int = 200
    max_decisions: int = 200
    history_length: int = 8
    small_fraction: float = 0.01
    large_fraction: float = 0.10
    success_reward: float = 1.0
    oracle_cost: float = 0.01

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in
               (self.oracle_budget, self.max_decisions, self.history_length)):
            raise ValueError("Budgets and history_length must be positive integers")
        if not 0 < self.small_fraction <= self.large_fraction <= 1:
            raise ValueError("Scales must satisfy 0 < small_fraction <= large_fraction <= 1")
        if any(not math.isfinite(value) or value < 0 for value in
               (self.success_reward, self.oracle_cost)):
            raise ValueError("Reward coefficients must be finite and nonnegative")


class UUVRLEnv(gym.Env):
    """Sparse vector state. Each decision may include automatic refinement.

    Actions 0–3 and 4–7 are up, down, left, right at small and large
    scales. Action 8 uniformly samples an unqueried cell. Masked actions
    are zero-query no-ops that still consume a decision.
    """

    GLOBAL_ACTION = 8
    DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(self, grid: UUVMap, config: UUVRLConfig | None = None):
        super().__init__()
        self.config = config or UUVRLConfig()
        self._queries = UUVQueryEnv(grid)
        self.shape = self._queries.shape
        self._axis_description = tuple(
            value / (1 + abs(value))
            for axis in (grid.release_time_list, grid.speed_list)
            for value in (float(axis[0]), float(axis[-1]),
                          float(np.min(np.diff(axis))) if len(axis) > 1 else 0.0)
        )
        self._scales = tuple(
            tuple(max(1, math.floor(fraction * (size - 1) + 0.5)) for size in self.shape)
            for fraction in (self.config.small_fraction, self.config.large_fraction)
        )
        self.action_space = spaces.Discrete(9)
        self.observation_space = spaces.Box(
            -1.0, 1.0, (22 + 4 * self.config.history_length,), dtype=np.float32
        )
        self._done = True

    def _normalize(self, position: Position) -> tuple[float, float]:
        return tuple(index / max(1, size - 1) for index, size in zip(position, self.shape))

    def _remember(self, position: Position, label: int) -> None:
        self._current = position
        if position not in self._known:
            self._known[position] = label
            self._counts[label] += 1
        self._history.append((*self._normalize(position), label, 1))

    def _observation(self) -> np.ndarray:
        budget = self.config.oracle_budget
        zeros, ones = self._counts
        total = zeros + ones
        # Candidate block is [valid, zero_rc, one_rc, normalized L1 distance].
        bracket = (0, 0, 0, 0, 0, 0)
        if self._bracket is not None:
            zero, one = self._bracket
            distance = self._distance(zero, one)
            bracket = (1, *self._normalize(zero), *self._normalize(one),
                       distance / max(1, sum(self.shape) - 2))
        recent = list(reversed(self._history))
        recent.extend([(0, 0, 0, 0)] * (self.config.history_length - len(recent)))
        return np.asarray(
            [*self._normalize(self._current), self._known[self._current],
             total / budget, (budget - total) / budget,
             zeros / budget, ones / budget, zeros / total, ones / total,
             (self.config.max_decisions - self._decisions) / self.config.max_decisions,
             *self._axis_description, *bracket,
             *(value for record in recent for value in record)],
            dtype=np.float32,
        )

    def _direction_targets(self) -> dict[int, Position]:
        targets = {}
        used = set()
        for scale, (row_stride, col_stride) in enumerate(self._scales):
            for direction, (dr, dc) in enumerate(self.DIRECTIONS):
                target = (self._current[0] + dr * row_stride,
                          self._current[1] + dc * col_stride)
                row, col = target
                if (0 <= row < self.shape[0] and 0 <= col < self.shape[1]
                        and target not in self._known and target not in used):
                    targets[4 * scale + direction] = target
                    used.add(target)
        return targets

    def action_masks(self) -> np.ndarray:
        """Mask for the current decision, with lower action IDs owning duplicates."""
        mask = np.zeros(self.action_space.n, dtype=bool)
        if not self._done and self._remaining() > 0:
            mask[list(self._direction_targets())] = True
            mask[self.GLOBAL_ACTION] = len(self._known) < math.prod(self.shape)
        return mask

    def _random_unknown(self) -> Position:
        size = math.prod(self.shape)
        cols = self.shape[1]
        # Select a rank in the complement of the known flat indices.
        flat = int(self.np_random.integers(size - len(self._known)))
        for occupied in sorted(r * cols + c for r, c in self._known):
            if occupied > flat:
                break
            flat += 1
        return divmod(flat, cols)

    def _remaining(self) -> int:
        return self.config.oracle_budget - self._queries.get_oracle_call_count()

    @staticmethod
    def _distance(a: Position, b: Position) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _refine(self) -> None:
        zero, one = self._bracket
        while self._distance(zero, one) > 1 and self._remaining() > 0:
            if self._queries.get_discovered_boundary() is not None:
                break
            point = midpoint(zero, one)
            if self._query(point) == 0:
                zero = point
            else:
                one = point
            self._bracket = (zero, one)

    def _query(self, position: Position) -> int:
        label = self._queries.query(*position)
        self._remember(position, label)
        return label

    def _info(self, calls: int, reason: str | None, invalid: bool = False) -> dict:
        boundary = self._queries.get_discovered_boundary()
        return {
            "position": self._current,
            "action_mask": self.action_masks(),
            "invalid_action": invalid,
            "oracle_calls_this_transition": calls,
            "actual_oracle_calls": self._queries.get_oracle_call_count(),
            "query_requests": self._queries.get_query_count(),
            "cache_hits": self._queries.get_cache_hit_count(),
            "unique_queries": len(self._known),
            "decision_count": self._decisions,
            "success": boundary is not None,
            "boundary": boundary,
            "termination_reason": reason,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start = (options or {}).get("start_position")
        if start is None:
            start = tuple(int(self.np_random.integers(size)) for size in self.shape)
        start = tuple(start)
        label = self._queries.reset(*start)
        self._known = {}
        self._counts = [0, 0]
        self._history = deque(maxlen=self.config.history_length)
        self._bracket = None
        self._decisions = 0
        self._done = False
        self._start = (start, label)
        self._remember(start, label)
        return self._observation(), self._info(1, None)

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset before step or after the episode ends")
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside Discrete(9)")
        action = int(action)
        before = self._queries.get_oracle_call_count()
        invalid = not self.action_masks()[action]
        self._decisions += 1
        if not invalid:
            target = (self._random_unknown() if action == self.GLOBAL_ACTION
                      else self._direction_targets()[action])
            label = self._query(target)
            start, start_label = self._start
            if label != start_label:
                self._bracket = (target, start) if label == 0 else (start, target)
                self._refine()

        success = self._queries.get_discovered_boundary() is not None
        if success:
            reason = "boundary_found"
        elif self._remaining() == 0:
            reason = "oracle_budget"
        elif len(self._known) == math.prod(self.shape):
            reason = "no_legal_actions"
        elif self._decisions == self.config.max_decisions:
            reason = "decision_limit"
        else:
            reason = None
        terminated = reason in ("boundary_found", "no_legal_actions")
        truncated = reason in ("oracle_budget", "decision_limit")
        self._done = terminated or truncated
        calls = self._queries.get_oracle_call_count() - before
        reward = self.config.success_reward * success - self.config.oracle_cost * calls
        return self._observation(), float(reward), terminated, truncated, self._info(calls, reason, invalid)
