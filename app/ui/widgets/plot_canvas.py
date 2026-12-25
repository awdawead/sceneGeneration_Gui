from __future__ import annotations

import math
from collections import defaultdict

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QBrush, QPolygonF, QPixmap, QImage, QFont
from PyQt6.QtWidgets import QToolTip, QWidget
from app.services.scenario_labels import variable_label


class PlotCanvas(QWidget):
    """Small dependency-free plot used for the live demo visualizations."""

    def __init__(self, title: str, kind: str = "scatter", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.speed_unit = "kn"
        self.title, self.kind = title, kind
        self.seeds: list[object] = []
        self.results: list[object] = []
        self.filling = []
        self.recommendation_regions = []
        self.truth_layers = ([], [])
        self.decision_grid = None
        self._grid_cache = None
        self._grid_cache_key = None
        self.a_min, self.a_max, self.b_min, self.b_max = 0.0, 2.0, 0.0, 2.0
        self.setMinimumHeight(250)
        if kind == "trajectory":
            self.setMinimumHeight(250)
            self.setMouseTracking(True)

    def set_bounds(self, a_min: float, a_max: float, b_min: float, b_max: float) -> None:
        self.a_min, self.a_max, self.b_min, self.b_max = a_min, a_max, b_min, b_max
        self.update()

    def set_grid(self, grid) -> None:
        if self.decision_grid is not grid:
            self.decision_grid = grid
            self._grid_cache_key = None
            self.update()

    def set_truth_layers(self, layers):
        self.truth_layers = layers
        self._grid_cache_key = None
        self.update()

    def set_recommendation_regions(self, regions):
        self.recommendation_regions = list(regions)
        self.update()

    def save_truth_validation_png(self, path, points, *, only_success=False):
        """Save the full truth grid with selected validation points highlighted."""
        x_span = max(1e-12, self.a_max - self.a_min)
        y_span = max(1e-12, self.b_max - self.b_min)
        plot_width = 1100
        plot_height = max(360, round(plot_width * y_span / x_span))
        width, height = plot_width + 120, plot_height + 100
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        image.fill(QColor("#061a2b"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        left, top = 65, 28
        rect = QRectF(left, top, plot_width, plot_height)
        painter.setPen(QPen(QColor("#24536a"), 1))
        painter.setBrush(QColor("#08283b"))
        painter.drawRect(rect)
        painter.setFont(QFont("Microsoft YaHei", 11))
        painter.setPen(QColor("#90e6fa"))
        painter.drawText(QRectF(8, 3, width - 16, 22), Qt.AlignmentFlag.AlignLeft,
                         "场景1 · 关键场景验证图")

        def mapped(a, b):
            return QPointF(rect.left() + (a - self.a_min) / x_span * rect.width(),
                           rect.bottom() - (b - self.b_min) / y_span * rect.height())

        painter.setPen(QPen(QColor("#1b3c53"), 1))
        for step in range(5):
            x = rect.left() + rect.width() * step / 4
            y = rect.top() + rect.height() * step / 4
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QColor("#9bd7ee"))
        painter.drawText(QRectF(rect.left(), rect.bottom() + 5, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "释放时间 (s)")
        painter.drawText(QRectF(2, rect.top() - 2, 58, 22), Qt.AlignmentFlag.AlignRight,
                         f"速度 ({self.speed_unit})")

        layers = ((QColor("#f14b9a"), self.truth_layers[1]),) if only_success else (
            (QColor("#347fdf"), self.truth_layers[0]),
            (QColor("#f14b9a"), self.truth_layers[1]),
        )
        for color, values in layers:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            for a, b in values:
                painter.drawEllipse(mapped(a, b), 4, 4)

        painter.setFont(QFont("Microsoft YaHei", 10))
        for a, b, label in points:
            if not (self.a_min <= a <= self.a_max and self.b_min <= b <= self.b_max):
                continue
            center = mapped(a, b)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#ffe066"), 3))
            painter.drawEllipse(center, 10, 10)
            painter.drawLine(center + QPointF(-7, -7), center + QPointF(7, 7))
            painter.drawLine(center + QPointF(-7, 7), center + QPointF(7, -7))
            painter.setPen(QColor("#fff1a8"))
            painter.drawText(center + QPointF(12, -9), label)
        painter.end()
        return image.save(str(path))

    def set_data(self, seeds: list[object], results: list[object], filling=()) -> None:
        self.seeds, self.results = seeds, results
        self.filling = list(filling)
        self.update()

    def _map(self, x: float, y: float, left: float, top: float, width: float, height: float) -> QPointF:
        x_ratio = (x - self.a_min) / max(1e-10, self.a_max - self.a_min)
        y_ratio = (y - self.b_min) / max(1e-10, self.b_max - self.b_min)
        return QPointF(left + x_ratio * width, top + (1.0 - y_ratio) * height)

    def _speed_label(self, speed):
        knots = speed if self.speed_unit == "kn" else speed * 3600 / 1852
        return f"{knots:.2f}"

    def _left_margin(self):
        metrics = self.fontMetrics()
        labels = [self._speed_label(self.b_min + (self.b_max - self.b_min) * i / 4) for i in range(5)]
        return max(42, 12 + max(metrics.horizontalAdvance(label) for label in labels))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#061a2b"))
        left, top, right, bottom = self._left_margin(), 30, 16, 44
        width, height = max(1, self.width() - left - right), max(1, self.height() - top - bottom)
        painter.setPen(QPen(QColor("#86a8bd"), 1)); painter.drawText(12, 19, self.title)
        painter.setPen(QPen(QColor("#1b3c53"), 1))
        for step in range(5):
            x = left + width * step / 4; y = top + height * step / 4
            painter.drawLine(QPointF(x, top), QPointF(x, top + height)); painter.drawLine(QPointF(left, y), QPointF(left + width, y))
        painter.setPen(QPen(QColor("#7c9bb0"), 1)); painter.drawLine(left, top, left, top + height); painter.drawLine(left, top + height, left + width, top + height)
        base = top + height
        center = Qt.AlignmentFlag.AlignCenter
        for step in range(5):
            fraction = step / 4
            x, y = left + width * fraction, base - height * fraction
            a = self.a_min + (self.a_max - self.a_min) * fraction
            b = self.b_min + (self.b_max - self.b_min) * fraction
            painter.drawLine(QPointF(x, base), QPointF(x, base + 4))
            painter.drawLine(QPointF(left - 4, y), QPointF(left, y))
            label = f"{a:.10g}"
            span = painter.fontMetrics().horizontalAdvance(label) + 4
            start = max(0, min(x - span / 2, self.width() - span))
            painter.drawText(QRectF(start, base + 5, span, 20), center, label)
            painter.drawText(QRectF(0, y - 10, left - 6, 20),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, self._speed_label(b))
        painter.setPen(QColor("#90e6fa"))
        painter.drawText(QRectF(4, top - 28, 100, 20), center,
                         f"{variable_label(1, 'b', '速度')} ({self.speed_unit})")
        painter.drawText(QRectF(left + width / 2 - 50, base + 21, 100, 20), center,
                         f"{variable_label(1, 'a', '释放时间')} (s)")
        if self.decision_grid is not None:
            self._draw_decision_grid(painter, left, top, width, height)
        if self.kind == "curve":
            self._draw_curve(painter, left, top, width, height)
        elif self.kind == "trajectory":
            if self.filling:
                self._draw_points(painter, self.filling, left, top, width, height, 2.7)
            self._draw_trajectory(painter, left, top, width, height)
            if self.filling:
                seed = self.filling[0]
                center = self._map(seed.a, seed.b, left, top, width, height)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for color, weight in (("#071a2b", 4), ("#ffd166", 2)):
                    painter.setPen(QPen(QColor(color), weight))
                    painter.drawEllipse(center, 11, 11)
        else:
            self._draw_scatter(painter, left, top, width, height)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#b7e3db"), 1.5, Qt.PenStyle.DashLine))
        for number, (a_min, a_max, b_min, b_max) in enumerate(self.recommendation_regions, 1):
            rect = QRectF(self._map(a_min, b_max, left, top, width, height),
                          self._map(a_max, b_min, left, top, width, height)).normalized()
            painter.drawRect(rect)

    @staticmethod
    def _segment_style(point):
        if point.kind == "refinement":
            return QColor("#c592ff"), Qt.PenStyle.DotLine, "边界细化"
        if point.action == 8:
            return QColor("#ffb55e"), Qt.PenStyle.DashLine, "全局跳转"
        return QColor("#48def7"), Qt.PenStyle.SolidLine, "策略查询"

    def _draw_trajectory(self, painter, left, top, width, height):
        painter.save()
        legend_font = painter.font()
        legend_font.setPixelSize(11)
        painter.setFont(legend_font)
        mapped = [self._map(p.a, p.b, left, top, width, height) for p in self.results]
        # Preserve the request list order, including refinement and cache hits.
        for previous, current, event in zip(mapped, mapped[1:], self.results[1:]):
            color, style, _ = self._segment_style(event)
            painter.setPen(QPen(color, 1.7, style))
            painter.drawLine(previous, current)
            dx, dy = current.x() - previous.x(), current.y() - previous.y()
            distance = math.hypot(dx, dy)
            if distance < 3:
                continue
            ux, uy = dx / distance, dy / distance
            size = min(8.0, distance * 0.3)
            anchor = QPointF(previous.x() + dx * 0.64, previous.y() + dy * 0.64)
            arrow = QPolygonF([
                anchor,
                QPointF(anchor.x() - size * ux + size * 0.5 * uy,
                        anchor.y() - size * uy - size * 0.5 * ux),
                QPointF(anchor.x() - size * ux - size * 0.5 * uy,
                        anchor.y() - size * uy + size * 0.5 * ux),
            ])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawPolygon(arrow)
        self._draw_scatter(painter, left, top, width, height)
        if not mapped:
            painter.restore()
            return
        # Distinct start/end symbols; repeated visits retain all query numbers.
        start, end = mapped[0], mapped[-1]
        painter.setPen(QPen(QColor("#4de3a5"), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(QRectF(start.x() - 7, start.y() - 7, 14, 14))
        painter.setPen(QPen(QColor("#64748b"), 4))
        painter.drawPolygon(QPolygonF([
            QPointF(end.x(), end.y()-9), QPointF(end.x()+9, end.y()),
            QPointF(end.x(), end.y()+9), QPointF(end.x()-9, end.y()),
        ]))
        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.drawPolygon(QPolygonF([
            QPointF(end.x(), end.y()-9), QPointF(end.x()+9, end.y()),
            QPointF(end.x(), end.y()+9), QPointF(end.x()-9, end.y()),
        ]))
        visits = defaultdict(list)
        for index, event in enumerate(self.results):
            visits[(event.a, event.b)].append(index)
        occupied = []
        label_every = max(1, math.ceil(len(self.results) / 40))
        if self.filling:
            label_every = len(mapped)
        for indices in visits.values():
            if not any(i in (0, len(mapped)-1) or i % label_every == 0 for i in indices):
                continue
            index = indices[-1]
            point = mapped[index]
            text = "/".join(str(i + 1) for i in indices)
            if len(indices) > 4:
                text = f"{indices[0]+1}/…/{indices[-1]+1}"
            if 0 in indices:
                text += " 起点"
            if len(mapped)-1 in indices:
                text += " 末点"
            label_width = painter.fontMetrics().horizontalAdvance(text) + 8
            options = [(8, -23), (8, 9), (-label_width-8, -23), (-label_width-8, 9),
                       (8, -43), (8, 27)]
            box = None
            for dx, dy in options:
                candidate = QRectF(point.x()+dx, point.y()+dy, label_width, 19)
                candidate.moveLeft(max(left, min(candidate.left(), left+width-label_width)))
                candidate.moveTop(max(top, min(candidate.top(), top+height-19)))
                if not any(candidate.intersects(other) for other in occupied):
                    box = candidate
                    break
            if box is None:
                if not (0 in indices or len(mapped)-1 in indices):
                    continue
                box = candidate
            occupied.append(box)
            painter.setPen(QPen(QColor("#54758c"), 0.8))
            painter.setBrush(QColor("#082034"))
            painter.drawRoundedRect(box, 3, 3)
            painter.setPen(QColor("#e8f6ff"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def mouseMoveEvent(self, event):
        if self.kind != "trajectory" or not self.results:
            return super().mouseMoveEvent(event)
        cursor = event.position()
        left = self._left_margin()
        width, height = max(1, self.width()-left-16), max(1, self.height()-74)
        nearest = min(self.results, key=lambda p: math.hypot(
            self._map(p.a, p.b, left, 30, width, height).x()-cursor.x(),
            self._map(p.a, p.b, left, 30, width, height).y()-cursor.y()))
        location = self._map(nearest.a, nearest.b, left, 30, width, height)
        if math.hypot(location.x()-cursor.x(), location.y()-cursor.y()) <= 10:
            entries = []
            for index, point in enumerate(self.results):
                if (point.a, point.b) == (nearest.a, nearest.b):
                    kind = "起点" if point.kind == "start" else self._segment_style(point)[2]
                    entries.append(f"{index+1}：{kind}" + ("（缓存命中）" if point.cache_hit else ""))
            self.setToolTip(f"释放时间={nearest.a:g} s，速度={self._speed_label(nearest.b)} {self.speed_unit}，结果={nearest.target_value:g}\n"
                            + "\n".join(entries))
        else:
            self.setToolTip("箭头表示查询先后；连线不代表中间节点已被评估。\n"
                            "实线：策略查询；虚线：全局跳转；点线：边界细化。")

    def mousePressEvent(self, event):
        """Show the selected grid/trajectory point details on click."""
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        left, top, right, bottom = self._left_margin(), 30, 16, 44
        width = max(1, self.width() - left - right)
        height = max(1, self.height() - top - bottom)
        if self.kind == "trajectory" and self.results:
            candidates = [(point.a, point.b, point) for point in self.results]
        elif self.decision_grid is not None:
            labels = {point: 0 for point in self.truth_layers[0]}
            labels.update({point: 1 for point in self.truth_layers[1]})
            candidates = [(a, b, labels.get((a, b))) for a, b in self.decision_grid.points]
        else:
            return
        nearest = min(
            candidates,
            key=lambda item: math.hypot(
                self._map(item[0], item[1], left, top, width, height).x() - event.position().x(),
                self._map(item[0], item[1], left, top, width, height).y() - event.position().y(),
            ),
        )
        point = self._map(nearest[0], nearest[1], left, top, width, height)
        if math.hypot(point.x() - event.position().x(), point.y() - event.position().y()) > 14:
            return
        if self.kind == "trajectory":
            item = nearest[2]
            text = (
                f"{variable_label(1, 'a', '释放时间')}：{item.a:g} s\n"
                f"{variable_label(1, 'b', '速度')}：{self._speed_label(item.b)} {self.speed_unit}\n"
                f"结果：{item.target_value:g}\n"
                f"来源：{self._segment_style(item)[2]}"
                + ("\n缓存命中" if item.cache_hit else "")
            )
        else:
            label = nearest[2]
            text = (
                f"{variable_label(1, 'a', '释放时间')}：{nearest[0]:g} s\n"
                f"{variable_label(1, 'b', '速度')}：{self._speed_label(nearest[1])} {self.speed_unit}\n"
                f"结果：{label if label is not None else '无数据'}"
            )
        QToolTip.showText(event.globalPosition().toPoint(), text, self)

    def _draw_decision_grid(self, painter, left, top, width, height):
        key = (self.width(), self.height(), self.a_min, self.a_max, self.b_min, self.b_max,
               id(self.decision_grid))
        if key != self._grid_cache_key:
            self._grid_cache = QPixmap(self.size())
            self._grid_cache.fill(Qt.GlobalColor.transparent)
            grid_painter = QPainter(self._grid_cache)
            if self.kind == "truth":
                rows, cols = self.decision_grid.shape
                diameter = max(1.0, min(7.0, width / rows * 0.92, height / cols * 0.92))
                grid_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                for color, points in zip(("#347de0", "#f25499"), self.truth_layers):
                    pen = QPen(QColor(color), diameter)
                    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    grid_painter.setPen(pen)
                    grid_painter.drawPoints(QPolygonF([self._map(a, b, left, top, width, height)
                                                       for a, b in points]))
            else:
                grid_painter.setPen(QPen(QColor("#2b4a60"), 1))
                grid_painter.drawPoints(QPolygonF([
                    self._map(a, b, left, top, width, height)
                    for a, b in self.decision_grid.points
                ]))
            grid_painter.end()
            self._grid_cache_key = key
        painter.drawPixmap(0, 0, self._grid_cache)

    def _draw_scatter(self, painter: QPainter, left: float, top: float, width: float, height: float) -> None:
        self._draw_points(painter, self.results, left, top, width, height, 3.3)
        for point in self.seeds:
            p = self._map(point.a, point.b, left, top, width, height)
            painter.setPen(QPen(QColor("#ec4899"), 2)); painter.setBrush(Qt.BrushStyle.NoBrush); painter.drawEllipse(p, 6, 6)

    def _draw_points(self, painter, results, left, top, width, height, radius):
        colors = (QColor("#347de0"), QColor("#f25499"))
        painter.setPen(Qt.PenStyle.NoPen)
        for point in results:
            p = self._map(point.a, point.b, left, top, width, height)
            painter.setBrush(colors[point.target_value == 1])
            painter.drawEllipse(p, radius, radius)

    def _draw_curve(self, painter: QPainter, left: float, top: float, width: float, height: float) -> None:
        if not self.results:
            return
        polygon = QPolygonF()
        for point in self.results:
            polygon.append(QPointF(left + point.iteration / max(1, self.results[-1].iteration) * width, top + (1.0 - point.score) * height))
        painter.setPen(QPen(QColor("#11d8ee"), 2)); painter.drawPolyline(polygon)
        last = polygon[-1]; painter.setBrush(QBrush(QColor("#ffffff"))); painter.drawEllipse(last, 4, 4)
