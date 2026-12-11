"""Sparse, episode-local black-box queries for a loaded UUV grid."""

import math
from operator import index

import numpy as np

from .uuv_map_loader import UUVMap


Position = tuple[int, int]


class UUVQueryEnv:
    """Expose point labels and the first confirmed (zero, one) neighbor pair."""

    def __init__(self, grid: UUVMap):
        self.shape = grid.success_matrix.shape
        self._speed = grid.speed_list
        self._release = grid.release_time_list
        self._oracle = grid.success_matrix.__getitem__
        self._clear()

    def _clear(self) -> None:
        self._cache: dict[Position, int] = {}
        self._requests = 0
        self._hits = 0
        self._calls = 0
        self._boundary: tuple[Position, Position] | None = None

    def _position(self, row: int, col: int) -> Position:
        if isinstance(row, (bool, np.bool_)) or isinstance(col, (bool, np.bool_)):
            raise TypeError("Grid coordinates must be integers")
        row, col = index(row), index(col)
        if not (0 <= row < self.shape[0] and 0 <= col < self.shape[1]):
            raise IndexError(f"Grid position {(row, col)} is outside {self.shape}")
        return row, col

    def reset(
        self, start_row: int | None = None, start_col: int | None = None,
        *, seed: int | None = None,
    ) -> int:
        if start_row is None and start_col is None and seed is not None:
            rng = np.random.default_rng(seed)
            start_row, start_col = (int(rng.integers(size)) for size in self.shape)
        elif start_row is None or start_col is None or seed is not None:
            raise ValueError("Pass both start indices or only seed for a random start")
        position = self._position(start_row, start_col)
        self._clear()
        self.start_position = position
        return self.query(*position)

    def query(self, row: int, col: int) -> int:
        position = self._position(row, col)
        self._requests += 1
        if position in self._cache:
            self._hits += 1
            return self._cache[position]
        self._calls += 1
        label = int(self._oracle(position))
        self._cache[position] = label
        if self._boundary is None:
            row, col = position
            for neighbor in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                other = self._cache.get(neighbor)
                if other is not None and other != label:
                    self._boundary = (position, neighbor) if label == 0 else (neighbor, position)
                    break
        return label

    @staticmethod
    def _axis_index(axis: np.ndarray, value: float, name: str) -> int:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        insertion = int(np.searchsorted(axis, value))
        matches = []
        for candidate in (insertion - 1, insertion):
            if 0 <= candidate < axis.size:
                point = float(axis[candidate])
                # Only admit round-off in the stored double-precision coordinates.
                if abs(value - point) <= 8 * max(math.ulp(value), math.ulp(point)):
                    matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"{name}={value} does not identify a unique grid point")
        return matches[0]

    def query_parameter(self, speed: float, release_time: float) -> int:
        row = self._axis_index(self._release, release_time, "release_time (s)")
        col = self._axis_index(self._speed, speed, "speed (kn)")
        return self.query(row, col)

    def get_query_count(self) -> int:
        """Number of valid requests, including the reset query and cache hits."""
        return self._requests

    def get_unique_query_count(self) -> int:
        return len(self._cache)

    def get_cache_hit_count(self) -> int:
        return self._hits

    def get_oracle_call_count(self) -> int:
        return self._calls

    def get_discovered_boundary(self) -> tuple[Position, Position] | None:
        return self._boundary
