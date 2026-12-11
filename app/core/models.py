from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .enums import EvaluationMode, ObjectiveDirection, RunState


@dataclass
class ScenarioConfig:
    scenario_id: int
    name: str
    description: str
    a_min: float = 0.0
    a_max: float = 2.0
    a_step: float = 0.1
    b_min: float = 0.0
    b_max: float = 2.0
    b_step: float = 0.1
    implemented: bool = True


@dataclass
class ExperimentConfig:
    evaluation_mode: EvaluationMode = EvaluationMode.CONTINUOUS
    direction: ObjectiveDirection = ObjectiveDirection.MAXIMIZE
    threshold: float = 0.90
    threshold_direction: str = "≥"
    max_evaluations: int = 200
    random_seed: int = 42
    training_rounds: int = 48
    seed_count: int = 8
    search_iterations: int = 160
    filling_max_iterations: int = 1000
    filling_max_no_improvement: int = 20


@dataclass
class EvaluationResult:
    target_value: float
    score: float
    is_critical: bool


@dataclass
class SeedPoint:
    a: float
    b: float
    score: float
    confirmed: bool = True
    iteration: int = 0
    grid_row: int = -1
    grid_col: int = -1
    source: str = "reinforcement_learning"


@dataclass
class SearchPoint:
    iteration: int
    a: float
    b: float
    target_value: float
    score: float
    is_critical: bool
    source: str = "模拟搜索"
    elapsed_ms: int = 0
    grid_row: int = -1
    grid_col: int = -1
    decision: int = 0
    action: int | None = None
    kind: str = "query"
    cache_hit: bool = False
    confirmed_seed: bool = False
    stage: str = "seed_selection"


@dataclass
class ExperimentSnapshot:
    state: RunState = RunState.IDLE
    current_iteration: int = 0
    total_iterations: int = 0
    score: float = 0.0
    best_score: float = 0.0
    seeds: list[SeedPoint] = field(default_factory=list)
    results: list[SearchPoint] = field(default_factory=list)
    logs: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    seed_results: list[SearchPoint] = field(default_factory=list)
    filling_results: list[SearchPoint] = field(default_factory=list)
    phase: str = "seed"
    current_round: int = 0

