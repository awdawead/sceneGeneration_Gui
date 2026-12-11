"""Fixed evaluation data and independent selectable coordinates."""

import hashlib
from threading import Event

import pytest

from app.core.decision_grid import DEFAULT_GRID, DecisionGrid
from app.core.models import ExperimentConfig
from app.integrations.case2_agent import Case2AgentRunner
from app.algorithms.seed_filling import SeedFillingRunner
from app.scenarios.scenario_one import load_truth


def test_subset_grid_queries_existing_labels_without_changing_file():
    table = load_truth()
    before = hashlib.sha256(table.path.read_bytes()).hexdigest()
    mtime = table.path.stat().st_mtime_ns
    grid = DecisionGrid.from_parameters(dict(DEFAULT_GRID, a_step=60, b_step=0.3))
    assert grid.shape == (46, 11)
    config = ExperimentConfig(filling_max_iterations=8)
    runner = Case2AgentRunner()
    seeds, trajectory = runner.run(1, config, Event(), Event(), lambda *_: None,
                                   lambda *_: None, decision_grid=grid)
    assert seeds
    assert all(grid.contains(p.a, p.b) for p in trajectory)
    assert all(table.query(p.a, p.b) == p.target_value for p in trajectory)
    filler = SeedFillingRunner()
    history = filler.run(config, seeds, Event(), Event(), lambda *_: None,
                         runner.last_metadata["csv_sha256"], decision_grid=grid)
    assert all(grid.contains(p.a, p.b) for p in history)
    assert all(table.query(p.a, p.b) == p.target_value for p in history)
    assert filler.last_metadata["total_scene_count"] == 506
    assert hashlib.sha256(table.path.read_bytes()).hexdigest() == before
    assert table.path.stat().st_mtime_ns == mtime


def test_unavailable_grid_can_be_generated_but_not_evaluated():
    grid = DecisionGrid.from_parameters(dict(DEFAULT_GRID, a_step=10))
    assert grid.contains(10, 2)
    with pytest.raises(ValueError, match="没有对应的试验结果"):
        grid.require_evaluation_points(load_truth().values)
    with pytest.raises(ValueError, match="没有对应的试验结果"):
        Case2AgentRunner().run(1, ExperimentConfig(), Event(), Event(),
                              lambda *_: None, lambda *_: None, decision_grid=grid)
