import hashlib
import re
from threading import Event

import pytest
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication, QComboBox, QFileDialog, QLabel, QMessageBox, QPushButton, QTabBar

from scenario_04.domain import DecisionDomainEnvironment, default_domain, select_axes
from scenario_04.paths import ASSET_ROOT
from scenario_04.runner import ScenarioFourRunner
from app.ui.main_window import MainWindow


@pytest.fixture(autouse=True)
def isolated_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(MainWindow, "_default_log_path", staticmethod(lambda: tmp_path / "scene1_experiments.log"))
    monkeypatch.setattr("scenario_04.ui.scenario_04_page.LOG_PATH", tmp_path / "scene4_experiments.log")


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
    assert [button.text() for button in page.tool_buttons.values()] == [
        "切片与布放", "运行控制", "技术指标", "参数配置", "优化过程数据", "已确认种子", "关键场景集合", "运行日志"]
    assert page.lower_stack.currentWidget() is page.overview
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
    assert not page.search_view.full_button.isEnabled() and not page.full_button.isEnabled()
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
    page.search_view.full_button.click()
    assert page.busy and not window.scene_buttons[1].isEnabled()
    wait_for_page(app, page)
    assert page.result is not None, page.logs.toPlainText()
    assert page.result["boundary"]["success"]
    assert page.initial_model.rowCount() == 1
    assert page.result["filling"]["iterations"] == 15
    window._show_data_page("运行日志")
    assert page.lower_stack.currentWidget() is page.log_page
    saved = page.log_page.path.read_text(encoding="utf-8")
    assert "单次试验结果" in saved and "本轮配置：完整优化试验" in saved
    assert "五维取值域" in saved and "填充迭代上限 15" in saved
    assert "本轮实验结果" in saved and "累计调用数字仿真次数" in saved
    assert re.search(r"\n\n\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] 本轮配置", saved)
    page.clear_log_button.click()
    assert not page.logs.toPlainText() and page.log_page.path.read_text(encoding="utf-8") == saved
    page.reload_log_button.click()
    assert page.logs.toPlainText() == saved.rstrip()
    assert "五维取值域" not in window.logs.toPlainText()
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
    page.search_view.locate.click()
    assert tuple(page.query_model.rows[-1]["state"]) in page.search_view.canvas.nodes
    assert int(page.metrics["仿真试验调用次数"].text()) == calls
    assert all(row["state"][0] in {0, 2, 4} for row in page.query_model.rows)
    assert page.fill_button.isEnabled()
    assert page.export_button.isEnabled()
    # Standalone filling consumes the existing in-memory boundary, not a stale file.
    page.start("fill")
    wait_for_page(app, page)
    assert page.result["metadata"]["mode"] == "fill"
    assert page.log_page.path.read_text(encoding="utf-8").startswith(saved)
    assert page.result["filling"]["iterations"] == 15
    assert page.trial_count == 2
    assert hashlib.sha256(data.read_bytes()).digest() == original_hash
    window._select_scene(1)
    assert window.controller.snapshot is scene_one_snapshot
    assert window.content_stack.currentIndex() == 0
    window._select_scene(4)
    assert window.scenario_four_page is page
    window._show_data_page("优化过程数据")
    assert page.lower_stack.currentWidget().model() is page.query_model
    page.domain_inputs[0]["maximum"].setValue(12)
    assert page.apply_domain()
    assert page.result is None and page.initial_model.rowCount() == 0
    assert not page.fill_button.isEnabled()
    window.close()


def test_scene_four_point_details_follow_slice_and_result_source(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._select_scene(4)
    page = window.scenario_four_page
    details = page.details
    assert not details.isWindow()
    assert not details.findChildren(QTabBar)
    assert details.plot.points[2] is None and details.plot.points[3] is not None
    state = next(iter(page.truth_view.canvas.nodes))
    page.truth_view.canvas.picked.emit(state)
    assert details.state == state
    assert f"#{page.scenario_ids[state]}" in page.truth_view.selection.text()
    assert not any("#" in label.text() for label in details.findChildren(QLabel))
    assert not details.findChildren(QComboBox)
    assert details.findChildren(QPushButton) == [details.area_button]
    assert details.area_button.isEnabled()
    assert details.plot.data[-1] == page.truth[state]
    assert page.truth_view.canvas.selected == page.search_view.canvas.selected == state
    assert details.fields[6].text().endswith("°")
    page.slice_settings.mode.setCurrentIndex(1)
    assert page.truth_view.canvas is page.truth_view.volume
    page.search_view.canvas.picked.emit(state)
    assert details.fields[-1].text() == "未调用"
    assert details.plot.data[-1] is None
    page.searched[state] = page.truth[state]
    page._draw_search()
    assert details.plot.data[-1] == page.truth[state]
    assert details.plot.area is details.area
    fixed = next(box for i, (_, box) in enumerate(page.slice_settings.inputs)
                 if i not in page.slice_settings.dimensions and box.count() > 1)
    fixed.setCurrentIndex((fixed.currentIndex() + 1) % fixed.count())
    assert details.state is None and details.plot.points[2] is None
    assert all(field.text() == "—" for field in details.fields)
    assert page.truth_view.canvas.selected is page.search_view.canvas.selected is None
    page.reset_button.click()
    assert page.slice_settings.dimensions == (2, 3) and not page.searched
    window.close()


def test_fixed_task_area_preserves_positions_and_custom_bounds(monkeypatch, tmp_path):
    from scenario_04.ui import point_details
    from scenario_04.ui.task_area import TaskArea
    config = tmp_path / "situation_config.json"
    config.write_bytes(point_details.CONFIG.read_bytes())
    monkeypatch.setattr(point_details, "CONFIG", config)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._select_scene(4)
    page = window.scenario_four_page
    details = page.details
    plot = details.plot
    window.resize(1480, 1050)
    window.show()
    app.processEvents()
    app.processEvents()
    assert plot.mapTo(details, plot.rect().topRight()).x() < details.legend.mapTo(
        details, details.legend.rect().topLeft()).x()
    assert all(field.mapTo(details, field.rect().topRight()).x() < plot.x() for field in details.fields)
    assert details.fields[0].isVisible() and plot.isVisible()
    nodes = list(page.truth_view.canvas.nodes)
    page.truth_view.canvas.picked.emit(nodes[0])
    rect, scale, points = plot.task_geometry()
    assert rect.width() > plot.width() * .9
    assert rect.width() / rect.height() == pytest.approx(6400 / 5100)
    assert details.area.bounds == (102.860764, 102.923646, 24.5616514, 24.607436)
    assert details.area.size_m == (6400, 5100)
    assert rect.width() / scale == pytest.approx(6400)
    assert rect.height() / scale == pytest.approx(5100)
    assert details.fixed == [(102.86088473, 24.58210832), (102.92318540, 24.59191112)]
    assert points[0].x() - rect.left() == pytest.approx(rect.width() * (102.86088473-102.860764) / 0.062882)
    assert points[1].y() - rect.top() == pytest.approx(rect.height() * (24.607436-24.59191112) / 0.0457846)
    page.search_view.canvas.picked.emit(nodes[-1])
    next_rect, next_scale, moved = plot.task_geometry()
    assert next_rect == rect and next_scale == scale
    assert points[:2] == moved[:2] and points[3] == moved[3] and points[2] != moved[2]
    assert all(rect.contains(point) for point in points + moved)
    area = details.area
    area.save(area.bounds)
    assert TaskArea(config, details.variables, details.fixed, details.latitude).size_m == (6400, 5100)
    old = config.read_bytes()
    with pytest.raises(ValueError):
        area.save((102.88, 102.90, 24.56, 24.61))
    assert config.read_bytes() == old
    bounds = (102.85, 102.95, 24.55, 24.62)
    area.save(bounds, (10000, 7800))
    assert plot.task_geometry()[1] != scale
    restored = TaskArea(config, details.variables, details.fixed, details.latitude)
    assert restored.bounds == bounds and restored.size_m == (10000, 7800)
    assert point_details.load_situation(config)[:2] == (details.latitude, details.fixed)
    window.close()


def test_overview_and_tools_fit_without_scrolling(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._select_scene(4)
    window.show()
    page = window.scenario_four_page
    scroll = window.scenario_four_scroll

    def check_fit():
        app.processEvents()
        app.processEvents()
        assert scroll.verticalScrollBar().maximum() == 0
        assert scroll.horizontalScrollBar().maximum() == 0
        assert page.truth_view.isVisible() and page.search_view.isVisible()
        assert page.truth_view.size() == page.search_view.size()

    for width, height in [(1180, 700), (1366, 768), (1920, 1080)]:
        window.resize(width, height)
        for mode in (0, 1):
            page.slice_settings.mode.setCurrentIndex(mode)
            page.truth_view.canvas.picked.emit(next(iter(page.truth_view.canvas.nodes)))
            check_fit()
            assert page.details.plot.isVisible() and page.slice_settings.isVisible()
            assert page.slice_settings.size() == page.details.size()
            assert all(field.isVisible() for field in page.details.fields)
            if width == 1180:
                for panel, button in page.tool_buttons.items():
                    button.click()
                    check_fit()
                    assert panel.isVisible() and button.isChecked()
                page.tool_buttons[page.overview].click()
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
    page.full_button.click()
    assert not page.full_button.isEnabled() and not page.search_view.full_button.isEnabled()
    page.pause_button.click()
    assert page.pause_event.is_set() and page.resume_button.isEnabled()
    loop = QEventLoop()
    QTimer.singleShot(100, loop.quit)
    loop.exec()
    assert entered.is_set() and page.busy and page.query_model.rowCount() == 0
    page.resume_button.click()
    assert not page.pause_event.is_set()
    page.stop_button.click()
    wait_for_page(app, page)
    assert not page.busy
    assert page.search_view.full_button.isEnabled() and page.full_button.isEnabled()
    assert page.result["boundary"]["termination_reason"] == "stopped"
    assert page.result["filling"] is None
    assert page.initial_model.rowCount() == 0
    assert not page.fill_button.isEnabled()
    assert window.scene_buttons[1].isEnabled()
    window.close()
