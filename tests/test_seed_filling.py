"""Validate the supplied filling strategy against its original CLI kernel."""

import csv
import importlib.util
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest

from app.algorithms.seed_filling import SeedFillingRunner
from app.core.models import ExperimentConfig, SeedPoint
from app.scenarios.scenario_one import load_truth


def positive_seed():
    table = load_truth()
    a, b = next(key for key, label in table.values.items() if label == 1)
    return SeedPoint(a, b, 1, grid_row=table.axis_a.index(a), grid_col=table.axis_b.index(b))


def test_supplied_algorithm_query_sequence_matches(monkeypatch, tmp_path):
    # The original CLI loader and plotting are outside its algorithm kernel.
    stub = ModuleType("csv_black_box")
    stub.load_csv_black_box = lambda *_: None
    monkeypatch.setitem(sys.modules, "csv_black_box", stub)
    path = Path("data/seed_filling/reference/run_speed_release_seed_filling.py")
    spec = importlib.util.spec_from_file_location("reference_seed_filling", path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    monkeypatch.setattr(reference, "_write_visualization", lambda *_: None)
    monkeypatch.setattr(reference, "_write_search_gif", lambda *_: None)
    table = load_truth()
    positions = set()

    class Oracle:
        shape = table.shape
        speed_mps = table.axis_b
        release_time_s = table.axis_a

        def query(self, row, col):
            positions.add((row, col))
            return table.query(table.axis_a[row], table.axis_b[col])

        @property
        def unique_query_count(self):
            return len(positions)

    config = ExperimentConfig(filling_max_iterations=50, filling_max_no_improvement=20)
    inputs = SimpleNamespace(
        effective_config={"search_config": {"max_iterations": 50, "max_no_improvement": 20}},
        random_seed=config.random_seed, oracle=Oracle(), agent_result=None,
    )
    seed = positive_seed()
    original_result = reference.run_csv_seed_filling(inputs, tmp_path / "original", (seed.grid_row, seed.grid_col))
    with (tmp_path / "original/trajectory.csv").open(encoding="utf-8-sig") as stream:
        original = list(csv.DictReader(stream))
    runner = SeedFillingRunner()
    events = runner.run(config, [positive_seed()], Event(), Event(), lambda *_: None)
    assert [(p.grid_row, p.grid_col, int(p.target_value), p.decision) for p in events] == [
        (int(row["row"]), int(row["col"]), int(row["label"]), int(row["round"]))
        for row in original
    ]
    assert runner.last_metadata["critical_scene_count"] == original_result["critical_scene_count"]
    assert runner.last_metadata["termination_reason"] == original_result["termination_reason"]
    assert len({(p.a, p.b) for p in events}) == len(events)
    assert all(table.query(p.a, p.b) == p.target_value for p in events)
    assert all(p.is_critical == (p.target_value == 1) for p in events)


def test_filling_requires_confirmed_seed_and_unchanged_truth():
    runner = SeedFillingRunner()
    with pytest.raises(ValueError, match="确认标签1"):
        runner.run(ExperimentConfig(), [], Event(), Event(), lambda *_: None)
    with pytest.raises(ValueError, match="发生变化"):
        runner.run(ExperimentConfig(), [positive_seed()], Event(), Event(), lambda *_: None, "wrong_digest")


def test_filling_pause_resume_and_stop_keep_partial_history():
    runner = SeedFillingRunner()
    pause, stop, reached = Event(), Event(), Event()
    recorded = []

    def progress(_, point):
        recorded.append(point)
        if len(recorded) == 3:
            pause.set()
            reached.set()
        if len(recorded) == 8:
            stop.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(runner.run, ExperimentConfig(), [positive_seed()], pause, stop, progress)
        try:
            assert reached.wait(5)
            with pytest.raises(TimeoutError):
                task.result(timeout=0.05)
            assert len(recorded) == 3
        finally:
            pause.clear()
        result = task.result(timeout=5)
    assert result == recorded and len(result) == 8
    assert runner.last_metadata["termination_reason"] == "stopped"
