"""Verify topology, exact quota and editable grid data consistency."""

from collections import deque
from dataclasses import replace
from threading import Event

import pytest

from app.algorithms.seed_filling import SeedFillingRunner
from app.core.enums import ObjectiveDirection
from app.core.models import ExperimentConfig, SeedPoint
from app.scenarios.scenario_one import ScenarioOne, load_truth
from app.services.truth_generation import DEFAULT_GRID, axis_values, generate_truth, make_regions


def components(points):
    unknown = set(points)
    sizes = []
    while unknown:
        queue = deque([unknown.pop()])
        size = 0
        while queue:
            row, col = queue.popleft()
            size += 1
            for neighbor in ((row-1,col), (row+1,col), (row,col-1), (row,col+1)):
                if neighbor in unknown:
                    unknown.remove(neighbor)
                    queue.append(neighbor)
        sizes.append(size)
    return sorted(sizes)


@pytest.mark.parametrize("rows,cols", [(136,31), (12,11), (11,30), (2,10), (10,2)])
def test_regions_have_exact_quota_and_two_connected_components(rows, cols):
    points = make_regions(rows, cols)
    sizes = components(points)
    assert len(sizes) == 2
    assert sum(sizes) == (rows*cols + 2)//5
    assert sizes[1] - sizes[0] <= 1


def test_project_truth_is_two_regions():
    table = load_truth()
    positives = {(i, j) for i, a in enumerate(table.axis_a) for j, b in enumerate(table.axis_b)
                 if table.query(a, b) == 1}
    assert components(positives) == [421, 422]
    assert sum(table.values.values()) == 843


def test_configuring_grid_only_changes_decision_coordinates(tmp_path):
    path = tmp_path / "truth.csv"
    generate_truth(path=path)
    scenario = ScenarioOne()
    scenario.dataset = load_truth(path)
    original = path.read_bytes()
    timestamp = path.stat().st_mtime_ns
    metadata = path.with_suffix(".metadata.json").read_bytes()
    grid = dict(DEFAULT_GRID, a_max=220, b_max=3)
    assert scenario.configure_grid(grid)
    assert scenario.dataset.shape == (136, 31)
    assert scenario.decision_grid.shape == (12, 11)
    assert len(scenario.grid_points()) == 132
    assert scenario.config.a_max == 220
    assert scenario.target(220, 3) in (0, 1)
    assert path.read_bytes() == original
    assert path.stat().st_mtime_ns == timestamp
    assert path.with_suffix(".metadata.json").read_bytes() == metadata
    assert not (tmp_path / "backups").exists()
    assert not scenario.configure_grid(grid)


def test_grid_validation():
    for args in ((0, 1, 0), (2, 1, 0.1), (0, 1, 0.3)):
        with pytest.raises(ValueError):
            axis_values(*args)


def test_max_and_min_select_opposite_seed_and_expand_target(monkeypatch):
    table = load_truth()
    pair = []
    for label in (0, 1):
        a, b = next(key for key, value in table.values.items() if value == label)
        pair.append(SeedPoint(a, b, label, grid_row=table.axis_a.index(a), grid_col=table.axis_b.index(b)))
    for direction, label in ((ObjectiveDirection.MAXIMIZE, 1), (ObjectiveDirection.MINIMIZE, 0)):
        runner = SeedFillingRunner()
        config = ExperimentConfig(direction=direction, filling_max_iterations=12)
        result = runner.run(config, pair, Event(), Event(), lambda *_: None)
        assert result[0].target_value == label
        assert runner.last_metadata["target_label"] == label
        assert all(p.score == (p.target_value if label == 1 else 1-p.target_value) for p in result)
        assert all(p.is_critical == (p.target_value == 1) for p in result)
