"""Business display rules independent of the algorithm implementation."""

from PyQt6.QtWidgets import QApplication

from app.core.enums import EvaluationMode
from app.core.models import ExperimentSnapshot, SearchPoint, SeedPoint
from app.services.result_summary import summarize, effective_initials, discovery_round, discovered_scenes
from app.ui.widgets.result_model import ResultTableModel


def test_statistics_cache_retrials_and_zero_denominator():
    first = SearchPoint(1, 0, 2, 1, 1, False)
    cached = SearchPoint(2, 0, 2, 1, 1, False, cache_hit=True)
    again = SearchPoint(1, 0, 2, 1, 1, True, stage="seed_filling", decision=8)
    seed = SeedPoint(0, 2, 1)
    snapshot = ExperimentSnapshot(results=[first, cached, again], seeds=[seed, SeedPoint(20, 2, 0)])
    stats = summarize(snapshot, 1)
    assert stats.trial_count == 2 and stats.ratio_text == "200.0%"
    assert stats.initial_count == 1 and stats.critical_count == 1
    assert summarize(snapshot, 0).ratio_text == "--"
    assert effective_initials(snapshot.seeds, EvaluationMode.CONTINUOUS) == snapshot.seeds


def test_display_discovery_round_uses_original_decision():
    event = SearchPoint(17, 20, 2, 1, 1, False, decision=4)
    initial = SeedPoint(20, 2, 1, iteration=17)
    assert discovery_round(initial, [event]) == 4
    assert discovery_round(initial, []) is None
    model = ResultTableModel(seed_mode=True)
    model.set_rows([initial], [event])
    assert model.data(model.index(0, 4)) == 4
    a = SearchPoint(99, 20, 2, 1, 1, True, decision=8, kind="local_expansion", stage="seed_filling")
    b = SearchPoint(100, 20, 2, 1, 1, True, decision=9, kind="global_random", stage="seed_filling")
    model = ResultTableModel(critical_mode=True)
    model.set_rows(discovered_scenes([a, b]))
    assert model.rowCount() == 1
    assert model.data(model.index(0, 0)) == 1
    assert model.data(model.index(0, 4)) == 8
    assert model.data(model.index(0, 5)) == "局部扩展"
    assert all(name not in model.headers for name in ("动作", "关键场景", "行", "列"))


def test_panel_navigation_replay_and_configuration_isolation(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    from app.ui.main_window import MainWindow
    window = MainWindow()
    window.show()
    app.processEvents()
    buttons = (window.pause_button, window.resume_button, window.stop_button, window.reset_button)
    assert len({b.y() for b in buttons}) == 1
    assert max(b.width() for b in buttons)-min(b.width() for b in buttons) <= 1
    assert window.seed_canvas.height() >= 280 and window.confirmed_canvas.height() >= 280
    assert window.seed_view.size() == window.filling_view.size()
    window.seed_spin.setValue(123)
    window.filling_iterations.setValue(27)
    window._query()
    snapshot = window.controller.snapshot
    for name, button in window.page_buttons.items():
        button.click()
        assert window.tabs.currentWidget() is window.data_pages[name]
        assert window.controller.snapshot is snapshot
    window._select_scene(2)
    assert window.controller.config.random_seed == 42
    window._select_scene(1)
    assert window.seed_spin.value() == 123 and window.filling_iterations.value() == 27
    assert window.controller.snapshot is snapshot
    assert window.query_result.text() == "0"
    points = [SearchPoint(i, 20*i, 2.2, 0, 0, False) for i in range(1, 4)]
    view = window.seed_view
    view.set_history([], points)
    view.play.click()
    view._advance()
    assert len(view.canvas.results) == 1
    view.play.click()
    assert not view.timer.isActive()
    view.show_all()
    assert view.canvas.results == points
    assert snapshot.results != points
    # Controls moved without duplicate business signal connections.
    assert window.run_box.isAncestorOf(window.query_button)
    assert window.run_box.isAncestorOf(window.export_button)
    assert window.parameter_box.isAncestorOf(window.seed_spin)
    assert window.parameter_box.isAncestorOf(window.filling_iterations)
    assert window.seed_view.progress is not window.filling_view.progress
    window.close()


def test_reference_layout_resizes_without_horizontal_overflow(monkeypatch):
    from pathlib import Path
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    from app.ui.main_window import MainWindow
    old_style = app.styleSheet()
    path = Path(__file__).resolve().parents[1] / "app/ui/styles/dark_theme.qss"
    app.setStyleSheet(path.read_text(encoding="utf-8").replace("url(", f"url({path.parent.as_posix()}/"))
    window = MainWindow()
    try:
        window.show()
        window.table_model.set_rows([SearchPoint(i, 20*i, 2, 0, 0, False) for i in range(1, 21)])
        for width, height in ((1366, 768), (1536, 1024), (1920, 1080)):
            window.resize(width, height)
            app.processEvents()
            assert window.content_scroll.horizontalScrollBar().maximum() == 0
            assert abs(window.seed_view.width()-window.filling_view.width()) <= 1
            assert window.seed_view.height() == window.filling_view.height()
            assert 0.12 <= window.sidebar.width()/window.width() <= 0.15
            buttons = (window.pause_button, window.resume_button, window.stop_button, window.reset_button)
            assert len({button.y() for button in buttons}) == 1
            assert max(b.width() for b in buttons)-min(b.width() for b in buttons) <= 1
            assert not window.optimization_button.isEnabled()
            assert window.query_a.decimals() == 2
            assert window.grid_inputs["a_max"].value() == 2700
            table = window.tabs.widget(0)
            assert table.visualRect(window.table_model.index(9, 0)).bottom() < table.viewport().height()
    finally:
        window.close()
        app.setStyleSheet(old_style)
