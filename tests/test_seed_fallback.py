"""Actual grid fallback and stage handoff without invented positive labels."""

import csv
import json
from threading import Event

import numpy as np
import pytest
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication

from app.algorithms.seed_filling import SeedFillingRunner
from app.core.enums import ObjectiveDirection, RunState
from app.core.models import ExperimentConfig, SeedPoint
from app.scenarios.scenario_one import ScenarioOne
from app.services.export_service import export_results
from app.workers.experiment_worker import ExperimentWorker


@pytest.mark.parametrize("direction", list(ObjectiveDirection))
@pytest.mark.parametrize("label", [0, 1])
def test_random_initial_uses_current_grid_and_real_label(direction, label):
    scenario = ScenarioOne()
    scenario.configure_grid(dict(a_min=400, a_max=2000, a_step=40, b_min=2.4, b_max=4.6, b_step=0.2))
    grid = scenario.decision_grid
    random_seed = next(i for i in range(1000)
                       if scenario.target(*grid.points[int(np.random.RandomState(i).randint(len(grid.points)))]) == label)
    config = ExperimentConfig(direction=direction, random_seed=random_seed, filling_max_iterations=4)
    runner = SeedFillingRunner()
    history = runner.run(config, [], Event(), Event(), lambda *_: None,
                         decision_grid=grid, allow_random_initial=True)
    assert (history[0].a, history[0].b) == grid.points[int(np.random.RandomState(random_seed).randint(len(grid.points)))]
    assert history[0].kind == "random_initial" and history[0].target_value == label
    assert len(history) > 1  # A non-target initial label must not abort filling.
    assert all(grid.contains(p.a, p.b) and scenario.target(p.a, p.b) == p.target_value for p in history)
    assert runner.initial_seed.source == "random_grid" and runner.initial_seed.score == label
    again = SeedFillingRunner().run(config, [], Event(), Event(), lambda *_: None,
                                   decision_grid=grid, allow_random_initial=True)
    assert [(p.a, p.b) for p in history] == [(p.a, p.b) for p in again]


def test_rl_point_has_priority_and_existing_sequence_is_unchanged():
    scenario = ScenarioOne()
    a, b = next(p for p in scenario.decision_grid.points if scenario.target(*p) == 1)
    grid = scenario.decision_grid
    seed = SeedPoint(a, b, 1, grid_row=grid.axis_a.index(a), grid_col=grid.axis_b.index(b))
    config = ExperimentConfig(filling_max_iterations=8)
    strict = SeedFillingRunner().run(config, [seed], Event(), Event(), lambda *_: None)
    runner = SeedFillingRunner()
    fallback_enabled = runner.run(config, [seed], Event(), Event(), lambda *_: None, allow_random_initial=True)
    assert [(p.a, p.b, p.target_value) for p in strict] == [(p.a, p.b, p.target_value) for p in fallback_enabled]
    assert runner.last_metadata["initial_seed_source"] == "reinforcement_learning"


def test_full_worker_continues_after_real_rl_budget_exhaustion(tmp_path):
    scenario = ScenarioOne()
    config = ExperimentConfig(max_evaluations=2, search_iterations=1, filling_max_iterations=4)
    worker = ExperimentWorker(scenario, config, Event(), Event(), "full")
    completed, failed = [], []
    worker.completed.connect(lambda *args: completed.append(args))
    worker.failed.connect(failed.append)
    worker.run()
    assert not failed and len(completed) == 1
    seeds, records, metadata = completed[0]
    assert metadata["seed_selection_reason"] in ("oracle_budget", "decision_limit")
    assert metadata["optimization_executed"]
    assert metadata["seed_filling"]["initial_seed_source"] == "random_grid"
    assert len(seeds) == 1 and seeds[0].source == "random_grid"
    assert any(p.stage == "seed_selection" for p in records)
    assert any(p.kind == "random_initial" for p in records)
    export_results(tmp_path, config, seeds, records, scenario.config, metadata)
    assert (tmp_path / "search_process.gif").is_file()
    with (tmp_path / "seed_points.csv").open(encoding="utf-8-sig") as file:
        assert next(csv.DictReader(file))["source"] == "random_grid"
    assert json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))["optimization_executed"]


def test_ui_unsuccessful_rl_can_fill_but_idle_or_stopped_cannot(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from app.controllers import experiment_controller
    from app.services.export_service import make_run_dir
    from app.ui.main_window import MainWindow
    monkeypatch.setattr(experiment_controller, "make_run_dir", lambda sid: make_run_dir(sid, tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert not window.optimization_button.isEnabled()
    window.budget_spin.setValue(2)
    window.controller.config.search_iterations = 1
    window.filling_iterations.setValue(4)

    def finish():
        loop, timer = QEventLoop(), QTimer()
        timer.timeout.connect(lambda: loop.quit() if not window.controller.busy else None)
        timer.start(10)
        QTimer.singleShot(15000, loop.quit)
        loop.exec()
        timer.stop()
        assert not window.controller.busy

    window._start("seed")
    finish()
    assert window.controller.snapshot.seeds == []
    assert window.optimization_button.isEnabled()
    window._start("fill")
    finish()
    assert window.controller.snapshot.state == RunState.COMPLETED
    assert window.controller.snapshot.filling_results[0].kind == "random_initial"
    window.controller.snapshot.state = RunState.STOPPED
    assert not window.controller.can_start_filling
    window.close()


def test_stopped_rl_does_not_trigger_fallback():
    stop = Event()
    worker = ExperimentWorker(ScenarioOne(), ExperimentConfig(), Event(), stop, "full")
    worker.search_progress.connect(lambda *_: stop.set())
    result = []
    worker.completed.connect(lambda *args: result.append(args))
    worker.run()
    assert len(result) == 1
    assert not result[0][2].get("optimization_executed")
    assert not any(p.stage == "seed_filling" for p in result[0][1])
