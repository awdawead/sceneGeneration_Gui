"""Query-order rendering, including jumps, refinement and repeated visits."""

from dataclasses import asdict

from PIL import Image
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication

from app.core.models import SearchPoint
from app.services.animation_service import export_demo_animation
from app.ui.widgets.plot_canvas import PlotCanvas


def query_history():
    # Deliberately revisit the start after a global jump and refinement.
    return [
        SearchPoint(1, 20, 2.2, 0, 0, False, kind="start"),
        SearchPoint(2, 1600, 2.2, 0, 0, False, kind="active", action=0),
        SearchPoint(3, 1600, 4.8, 1, 1, False, kind="active", action=8),
        SearchPoint(4, 800, 4.0, 1, 1, False, kind="refinement", action=8),
        SearchPoint(5, 20, 2.2, 0, 0, False, kind="active", action=1, cache_hit=True),
    ]


def test_repeated_query_hover_preserves_all_visits(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    canvas = PlotCanvas("查询路径", kind="trajectory")
    canvas.resize(700, 350)
    canvas.set_bounds(0, 2700, 2, 5)
    history = query_history()
    original = [asdict(point) for point in history]
    canvas.set_data([], history)
    canvas.show()
    app.processEvents()
    assert not canvas.grab().isNull()
    position = canvas._map(20, 2.2, 42, 30, 642, 286)
    event = QMouseEvent(QEvent.Type.MouseMove, position, position,
                        Qt.MouseButton.NoButton, Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(canvas, event)
    assert "1：起点" in canvas.toolTip()
    assert "5：策略查询（缓存命中）" in canvas.toolTip()
    assert [asdict(point) for point in history] == original
    canvas.close()


def test_trajectory_export_preserves_order_and_distinguishes_segments(monkeypatch, tmp_path):
    from app.services import animation_service
    history = query_history()
    original = [asdict(point) for point in history]
    actual_edges = []
    draw_segment = animation_service._draw_query_segment

    def record_segment(draw, start, end, point):
        actual_edges.append((start, end, point.iteration))
        draw_segment(draw, start, end, point)

    monkeypatch.setattr(animation_service, "_draw_query_segment", record_segment)
    path = tmp_path / "trajectory.gif"
    export_demo_animation(path, history, "Query path", bounds=(0, 2700, 2, 5), show_path=True)
    # Last frame connects every request in order, including the return to start.
    assert [edge[2] for edge in actual_edges[-4:]] == [2, 3, 4, 5]
    assert actual_edges[-1][1] == actual_edges[-4][0]
    with Image.open(path) as gif:
        assert gif.n_frames == len(history)
    with Image.open(path.with_suffix(".png")) as png:
        colors = {color for _, color in png.convert("RGB").getcolors(png.width * png.height)}
    assert {(0x59, 0xb8, 0xff), (0xff, 0xb5, 0x5e), (0xc5, 0x92, 0xff)} <= colors
    assert [asdict(point) for point in history] == original

