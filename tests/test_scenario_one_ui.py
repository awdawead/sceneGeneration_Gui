"""Offscreen integration test for the real Qt worker and seed table."""

from PyQt6.QtCore import QEventLoop, QTimer, Qt
from PyQt6.QtWidgets import QApplication

from app.core.enums import RunState
from app.scenarios.scenario_one import load_truth
from app.ui.main_window import MainWindow


def test_ui_worker_csv_and_export(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from app.controllers import experiment_controller
    from app.services.export_service import make_run_dir
    monkeypatch.setattr(experiment_controller, "make_run_dir", lambda sid: make_run_dir(sid, tmp_path))
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.resize(1366, 768)
    window.show()
    app.processEvents()
    search = window.search_view
    truth = window.truth_view.canvas
    assert search.canvas.kind == "trajectory"
    assert truth.kind == "truth"
    assert {point: value for value, layer in enumerate(truth.truth_layers)
            for point in layer} == load_truth().values
    counts = []
    search.progress.valueChanged.connect(counts.append)
    assert not window.optimization_button.isEnabled()
    window._query()
    assert window.query_result.text() == str(load_truth().query(0, 2))
    from PyQt6.QtWidgets import QLabel
    assert window.query_result.isReadOnly() and isinstance(window.query_description, QLabel)
    assert "非关键场景" in window.query_description.text()
    assert len(window.controller.snapshot.results) == 1
    assert list(window.scene_buttons) == [1, 2, 3, 4, 5]
    window._start()
    assert not window.start_button.isEnabled()
    loop = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if not window.controller.busy else None)
    timeout.start(20000)
    poll.start(10)
    loop.exec()
    poll.stop()
    timeout.stop()
    if window.controller.busy:
        window.controller.stop()
        window.controller.thread.quit()
        window.controller.thread.wait(10000)
        app.processEvents()
    assert not window.controller.busy
    snapshot = window.controller.snapshot
    assert snapshot.state == RunState.SEED_READY
    assert window.start_button.isEnabled()
    assert window.seed_model.rowCount() == 1
    assert len(snapshot.seeds) == 2
    for row in range(window.seed_model.rowCount()):
        for col in range(window.seed_model.columnCount()):
            assert window.seed_model.data(window.seed_model.index(row, col), Qt.ItemDataRole.DisplayRole) is not None
    assert window.table_model.rowCount() == len(snapshot.results)
    exported = list(tmp_path.glob("scenario_01/run_*"))
    assert len(exported) == 1
    assert (exported[0] / "seed_selection.gif").is_file()
    assert (exported[0] / "query_trajectory.csv").is_file()
    assert not (exported[0] / "search_process.gif").exists()
    assert window.optimization_button.isEnabled()
    saved_seeds = list(snapshot.seeds)
    window._select_scene(3)
    assert window.content_stack.currentIndex() == 1
    assert window.controller.start() is False
    window._select_scene(1)
    assert window.content_stack.currentIndex() == 0
    assert window.controller.snapshot.seeds == saved_seeds
    # Continue from the already confirmed positive seed through the actual Qt worker.
    window.filling_iterations.setValue(12)
    window._start("fill")
    timeout.start(20000)
    poll.start(10)
    loop.exec()
    poll.stop()
    timeout.stop()
    assert not window.controller.busy
    final = window.controller.snapshot
    assert final.state == RunState.COMPLETED
    assert final.metadata["optimization_executed"]
    assert final.filling_results[0].grid_row == next(s.grid_row for s in final.seeds if s.score == 1)
    assert window.critical_model.rowCount() == sum(p.is_critical for p in final.filling_results)
    assert search.canvas.results == final.seed_results
    assert search.canvas.filling == final.filling_results
    assert search.progress.value() == sum(not p.cache_hit for p in final.seed_results + final.filling_results)
    assert counts == sorted(counts)
    assert len(list(tmp_path.glob("scenario_01/run_*/search_process.gif"))) == 1
    counts.clear()
    window.filling_iterations.setValue(8)
    window._start("full")
    timeout.start(20000)
    poll.start(10)
    loop.exec()
    poll.stop()
    timeout.stop()
    assert not window.controller.busy
    assert window.controller.snapshot.state == RunState.COMPLETED
    assert window.controller.snapshot.seed_results
    assert window.controller.snapshot.filling_results
    assert window.controller.snapshot.metadata["seed_selection_reason"] == "boundary_found"
    assert window.controller.snapshot.metadata["seed_filling"]["iterations"] == 8
    assert counts == sorted(counts)
    assert search.canvas.results == window.controller.snapshot.seed_results
    assert search.canvas.filling == window.controller.snapshot.filling_results
    assert search.progress.value() == sum(not p.cache_hit for p in search.canvas.results + search.canvas.filling)
    assert not search.canvas.grab().isNull()
    # Product labels, tooltips and logs must not expose the storage backend.
    from PyQt6.QtWidgets import QLabel, QPushButton, QGroupBox
    texts = [w.text() for cls in (QLabel, QPushButton) for w in window.findChildren(cls)]
    texts += [w.title() for w in window.findChildren(QGroupBox)]
    texts += [window.tabs.tabText(i) for i in range(window.tabs.count())]
    texts += [window.logs.toPlainText(), window.statusBar().currentMessage()]
    assert all("csv" not in text.lower() and "真值表" not in text for text in texts)

    # The applied mesh constrains algorithms without modifying fixed test data.
    from app.services.truth_generation import generate_truth, DEFAULT_GRID
    from app.scenarios.scenario_one import load_truth as read_table
    import app.ui.main_window as ui_module
    path = tmp_path / "configured_truth.csv"
    generate_truth(path=path)
    window.controller.scenario.dataset = read_table(path)
    original_bytes = path.read_bytes()
    original_mtime = path.stat().st_mtime_ns
    window.grid_inputs["a_min"].setValue(400)
    window.grid_inputs["a_max"].setValue(2000)
    window.grid_inputs["a_step"].setValue(40)
    window.grid_inputs["b_min"].setValue(2.4)
    window.grid_inputs["b_max"].setValue(4.6)
    window.grid_inputs["b_step"].setValue(0.2)
    assert all(not widget.isReadOnly() for widget in window.grid_inputs.values())
    from PyQt6.QtWidgets import QMessageBox
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda _, title, text: notices.append(text))
    window._start("full")
    assert not window.controller.busy
    assert window.controller.scenario.decision_grid.shape == (136, 31)
    assert "应用" in notices[-1]
    current_page = window.tabs.currentWidget()
    window.apply_grid_button.click()
    assert window.tabs.currentWidget() is current_page
    assert "决策变量网格" not in [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert window.controller.scenario.dataset.shape == (136, 31)
    assert window.controller.scenario.decision_grid.shape == (41, 12)
    assert len(search.canvas.decision_grid.points) == 492
    assert truth.decision_grid is search.canvas.decision_grid
    assert window.controller.snapshot.seeds == []
    assert search.canvas.a_max == 2000
    assert truth.b_max == 4.6
    assert sum(map(len, truth.truth_layers)) == 492
    assert not search.canvas.results and not search.canvas.filling
    assert search.progress.value() == 0
    assert window.budget_spin.maximum() == 492
    window.direction_combo.setCurrentText("最小化")
    import app.integrations.case2_agent as agent_module
    import app.algorithms.seed_filling as filling_module
    monkeypatch.setattr(agent_module, "load_truth", lambda: read_table(path))
    monkeypatch.setattr(filling_module, "load_truth", lambda: read_table(path))
    window._start("full")
    timeout.start(20000)
    poll.start(10)
    loop.exec()
    poll.stop()
    timeout.stop()
    assert not window.controller.busy
    configured = window.controller.snapshot
    assert configured.metadata["objective_direction"] == "最小化"
    assert configured.metadata["grid_shape"] == [41, 12]
    assert configured.metadata["optimization_executed"]
    assert configured.filling_results[0].target_value == 0
    active_points = set(window.controller.scenario.decision_grid.points)
    assert all((p.a, p.b) in active_points for p in configured.results)
    assert path.read_bytes() == original_bytes
    assert path.stat().st_mtime_ns == original_mtime
    # Grid generation is allowed even when some nodes cannot be evaluated.
    # Running must then explain the missing results instead of fabricating them.
    from PyQt6.QtWidgets import QMessageBox
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: warnings.append(text))
    window.grid_inputs["a_step"].setValue(10)
    window.apply_grid_button.click()
    assert window.controller.scenario.decision_grid.shape == (161, 12)
    window._start("full")
    assert not window.controller.busy
    assert "没有对应的试验结果" in warnings[-1]
    assert path.read_bytes() == original_bytes
    window.close()
    app.processEvents()
