import hashlib
from threading import Event

import pytest
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from scenario_04.domain import DecisionDomainEnvironment, default_domain, select_axes
from scenario_04.paths import ASSET_ROOT
from scenario_04.runner import ScenarioFourRunner
from app.ui.main_window import MainWindow


def environment(domain=None):
    return DecisionDomainEnvironment(ASSET_ROOT / "data/processed/decision_space.csv",
                                     ASSET_ROOT / "configs/decision_space_config.json", domain=domain, seed=42)


def test_domain_preserves_model_coordinates_and_stride_neighbors():
    env = environment()
    space = dict(dimension=5, variables=env.variables)
    domain = default_domain(space)
    assert domain[-1]["step"] == 0  # The terminal longitude spacing is nonuniform.
    domain[0] = dict(minimum=8, maximum=16, step=4)
    restricted = environment(domain)
    assert restricted.selected_axes[0] == [0, 2, 4]
    state = (2, 0, 0, 0, 0)
    assert restricted.get_normalized_state(state) == env.get_normalized_state(state)
    assert restricted.next_state(state, 0) == (0, 0, 0, 0, 0)
    assert restricted.next_state(state, 1) == (4, 0, 0, 0, 0)
    assert not restricted.is_valid_state((1, 0, 0, 0, 0))
    assert restricted.selected_axes[-1][-1] == 11
    domain[0]["step"] = 1
    with pytest.raises(ValueError, match="没有对应"):
        select_axes(space, domain)


def wait_for_page(app, page, timeout_ms=20000):
    loop = QEventLoop()
    poll, timeout = QTimer(), QTimer()
    poll.timeout.connect(lambda: loop.quit() if not page.busy else None)
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    poll.start(10)
    timeout.start(timeout_ms)
    loop.exec()
    poll.stop()
    timeout.stop()
    if page.busy:
        page.stop()
        cleanup = QEventLoop()
        page.thread.finished.connect(cleanup.quit)
        QTimer.singleShot(10000, cleanup.quit)
        cleanup.exec()
        app.processEvents()
        pytest.fail("Scenario 4 worker timed out")


def test_scene_four_gui_full_seed_fill_domain_export_and_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    scene_one_snapshot = window.controller.snapshot
    window._select_scene(4)
    page = window.scenario_four_page
    assert page is not None
    assert "场景4" in window.scene_badge.text()
    assert page.tabs.count() == 8
    assert page.slice_settings.dimensions == (2, 3)
    assert len(page.truth_view.canvas.nodes) == 84
    original_run = page.runner.run
    monkeypatch.setattr(page.runner, "run", lambda **kw: original_run(output_root=tmp_path, **kw))
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda _, title, text: notices.append(text))
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: notices.append(text))
    data = ASSET_ROOT / "data/processed/decision_space.csv"
    original_hash = hashlib.sha256(data.read_bytes()).digest()
    page.domain_inputs[0]["maximum"].setValue(16)
    page.domain_inputs[0]["step"].setValue(4)
    page.start()
    assert not page.busy and "应用" in notices[-1]
    assert page.apply_domain()
    assert page.applied_axes[0] == [0, 2, 4]
    assert "max_queries" not in page.settings
    source_level = page.trial_inputs[0]
    assert [source_level.itemData(i) for i in range(source_level.count())] == [0, 2, 4]
    source_level.setCurrentIndex(1)
    page.trial_button.click()
    trial = page.query_model.rows[-1]
    assert trial["stage"] == "单次试验"
    assert trial["state"][0] == 2 and trial["label"] == environment().get_label(trial["state"])
    assert page.trial_result.text() == f"结果：{trial['label']}"
    assert page.trial_count == 1
    assert not page.filling_started
    assert page.metrics["已发现成功场景次数"].text() == "0"
    page.trial_button.click()
    assert page.trial_count == 2
    assert page.positive_model.rowCount() == 1
    assert not page.busy and not page.fill_button.isEnabled()
    assert page.export_button.isEnabled()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(tmp_path))
    page.export_button.click()
    assert len(list(tmp_path.glob("single_trials_*/single_trials.csv"))) == 1
    page.settings["max_iterations"].setValue(15)
    page.start("full")
    assert page.busy and not window.scene_buttons[1].isEnabled()
    wait_for_page(app, page)
    assert page.result is not None, page.logs.toPlainText()
    assert page.result["boundary"]["success"]
    assert page.initial_model.rowCount() == 1
    assert page.result["filling"]["iterations"] == 15
    assert page.query_model.rows[0] == trial
    assert page.query_model.rowCount() > page.result["filling"]["query_count"]
    assert page.queries == page.result["filling"]["query_count"]
    expected_positive = {tuple(r["state"]) for r in page.query_model.rows if r["label"] == 1}
    assert {tuple(r["state"]) for r in page.positive_model.rows} == expected_positive
    assert page.positive_model.rowCount() == len(expected_positive)
    assert int(page.metrics["已发现成功场景次数"].text()) == sum(page.searched.values())
    calls = sum(not e.get("cache_hit") for e in page.query_model.rows if e["stage"] != "单次试验")
    assert int(page.metrics["仿真试验调用次数"].text()) == calls
    page.slice_settings.x.setCurrentIndex(3)
    assert page.slice_settings.dimensions == (3, 2)
    page.slice_settings.locate.click()
    assert tuple(page.query_model.rows[-1]["state"]) in page.search_view.canvas.nodes
    assert int(page.metrics["仿真试验调用次数"].text()) == calls
    assert all(row["state"][0] in {0, 2, 4} for row in page.query_model.rows)
    assert page.fill_button.isEnabled()
    assert page.export_button.isEnabled()
    # Standalone filling consumes the existing in-memory boundary, not a stale file.
    page.start("fill")
    wait_for_page(app, page)
    assert page.result["metadata"]["mode"] == "fill"
    assert page.result["filling"]["iterations"] == 15
    assert page.trial_count == 2
    assert hashlib.sha256(data.read_bytes()).digest() == original_hash
    window._select_scene(1)
    assert window.controller.snapshot is scene_one_snapshot
    assert window.content_stack.currentIndex() == 0
    window._select_scene(4)
    assert window.scenario_four_page is page
    page.domain_inputs[0]["maximum"].setValue(12)
    assert page.apply_domain()
    assert page.result is None and page.initial_model.rowCount() == 0
    assert not page.fill_button.isEnabled()
    window.close()


def test_stop_preserves_partial_filling():
    runner = ScenarioFourRunner()
    stop = Event()
    queries = []

    def checkpoint():
        return not stop.is_set()

    def progress(kind, event):
        if kind == "fill_query":
            queries.append(event)
            if len(queries) >= 5:
                stop.set()

    result = runner.run(export=False, checkpoint=checkpoint, progress=progress)
    assert result["filling"]["termination_reason"] == "stopped"
    assert result["filling_history"]
    assert len(result["filling_history"]) == len(queries)


@pytest.mark.parametrize("full_run", [True, False])
def test_gui_uses_random_seed_when_no_boundary_is_found(monkeypatch, tmp_path, full_run):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._select_scene(4)
    page = window.scenario_four_page
    original = page.runner.run
    monkeypatch.setattr(page.runner, "run", lambda **kw: original(output_root=tmp_path, **kw))
    # Seed 42 already resolves a boundary at step zero on the bundled grid.
    page.settings["random_seed"].setValue(1)
    page.settings["max_steps"].setValue(0)
    page.settings["max_iterations"].setValue(5)
    if full_run:
        page.start("full")
    else:
        page.start("seed")
        wait_for_page(app, page)
        assert not page.filling_started
        assert page.fill_button.isEnabled()
        page.start("fill")
    wait_for_page(app, page)
    assert page.result["boundary"]["success"] is False
    assert page.result["filling"]["seed_source"] == "random_grid"
    assert page.result["filling"]["query_count"] > 1
    assert page.initial_model.rows[0]["stage"] == "随机初值"
    assert "随机初值填充" in page.state_label.text()
    window.close()


def test_gui_pause_resume_and_stop(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._select_scene(4)
    page = window.scenario_four_page
    original = page.runner.run
    entered = Event()

    def controlled(**kwargs):
        # Exercise the worker's real cooperative checkpoint before loading the model.
        entered.set()
        kwargs["checkpoint"]()
        return original(output_root=tmp_path, **kwargs)

    monkeypatch.setattr(page.runner, "run", controlled)
    page.start("full")
    page.pause()
    assert page.pause_event.is_set() and page.resume_button.isEnabled()
    loop = QEventLoop()
    QTimer.singleShot(100, loop.quit)
    loop.exec()
    assert entered.is_set() and page.busy and page.query_model.rowCount() == 0
    page.resume()
    assert not page.pause_event.is_set()
    page.stop()
    wait_for_page(app, page)
    assert not page.busy
    assert page.result["boundary"]["termination_reason"] == "stopped"
    assert page.result["filling"] is None
    assert page.initial_model.rowCount() == 0
    assert not page.fill_button.isEnabled()
    assert window.scene_buttons[1].isEnabled()
    window.close()
