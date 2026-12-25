"""Compact two-dimensional position view for the three-searcher scenario."""

import math

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget


class PositionPlot(QWidget):
    point_clicked = pyqtSignal(object)

    COLORS = (QColor("#67e8f9"), QColor("#f59e0b"), QColor("#c084fc"))

    def __init__(self, domain, parent=None):
        super().__init__(parent)
        self.domain = domain
        self.current_state = None
        self.boundary_pair = None
        self.selected_state = None
        self.current_label = None
        self.setMinimumHeight(360)
        self.setMouseTracking(True)

    def set_state(self, state=None, *, label=None, boundary_pair=None, selected_state=None):
        self.current_state = tuple(state) if state is not None else None
        self.current_label = label
        self.boundary_pair = boundary_pair
        self.selected_state = tuple(selected_state) if selected_state is not None else None
        self.update()

    def _plot_rect(self):
        return QRectF(62, 26, max(1, self.width() - 86), max(1, self.height() - 70))

    def _bounds(self):
        points = self.domain.positions
        return (min(p["longitude"] for p in points), max(p["longitude"] for p in points),
                min(p["latitude"] for p in points), max(p["latitude"] for p in points))

    def _map(self, longitude, latitude):
        rect = self._plot_rect()
        x0, x1, y0, y1 = self._bounds()
        x = rect.left() + (longitude - x0) / max(x1 - x0, 1e-12) * rect.width()
        y = rect.bottom() - (latitude - y0) / max(y1 - y0, 1e-12) * rect.height()
        return QPointF(x, y)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#061b2b"))
        rect = self._plot_rect()
        painter.setPen(QPen(QColor("#24536a"), 1))
        painter.setBrush(QColor("#08283b"))
        painter.drawRect(rect)

        for index in range(6):
            x = rect.left() + rect.width() * index / 5
            y = rect.top() + rect.height() * index / 5
            painter.setPen(QPen(QColor(40, 100, 125, 100), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))

        painter.setFont(QFont("Microsoft YaHei", 9))
        painter.setPen(QColor("#9bd7ee"))
        x0, x1, y0, y1 = self._bounds()
        painter.drawText(QRectF(rect.left(), rect.bottom() + 5, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "经度 (°)")
        painter.save()
        painter.translate(16, rect.center().y())
        painter.rotate(-90)
        painter.drawText(QRectF(-rect.height() / 2, -12, rect.height(), 22),
                         Qt.AlignmentFlag.AlignCenter, "纬度 (°)")
        painter.restore()
        painter.drawText(QRectF(2, rect.bottom() - 4, 57, 20), Qt.AlignmentFlag.AlignRight,
                         f"{y0:.6f}")
        painter.drawText(QRectF(2, rect.top() - 8, 57, 20), Qt.AlignmentFlag.AlignRight,
                         f"{y1:.6f}")
        painter.drawText(QRectF(rect.left() - 18, rect.bottom() + 22, 95, 20),
                         Qt.AlignmentFlag.AlignLeft, f"{x0:.6f}")
        painter.drawText(QRectF(rect.right() - 78, rect.bottom() + 22, 95, 20),
                         Qt.AlignmentFlag.AlignLeft, f"{x1:.6f}")

        # All catalog points are intentionally subdued; the plot emphasizes the
        # current three-searcher state and the boundary pair.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#456276"))
        for point in self.domain.positions:
            painter.drawEllipse(self._map(point["longitude"], point["latitude"]), 3.0, 3.0)

        if self.selected_state is not None:
            coordinates = self.domain.state_to_coordinates(self.selected_state)
            for offset in range(0, 6, 2):
                p = self._map(coordinates[offset], coordinates[offset + 1])
                painter.setPen(QPen(QColor("#facc15"), 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(p, 9, 9)

        if self.boundary_pair:
            target, opposite = self.boundary_pair
            for state, color, label in ((target, QColor("#34d399"), "边界目标"),
                                        (opposite, QColor("#f87171"), "相邻相反标签")):
                coordinates = self.domain.state_to_coordinates(state)
                p = self._map(coordinates[0], coordinates[1])
                painter.setPen(QPen(color, 2))
                painter.setBrush(color)
                painter.drawEllipse(p, 7, 7)
                painter.setPen(color)
                painter.drawText(p + QPointF(9, -8), label)

        if self.current_state is not None:
            coordinates = self.domain.state_to_coordinates(self.current_state)
            for index, offset in enumerate(range(0, 6, 2)):
                p = self._map(coordinates[offset], coordinates[offset + 1])
                color = self.COLORS[index]
                painter.setPen(QPen(color, 2))
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), 80))
                painter.drawEllipse(p, 8, 8)
                painter.setPen(color)
                painter.drawText(p + QPointF(9, 4), f"Searcher {index + 1}")

        painter.setPen(QColor("#c5eafa"))
        painter.drawText(QRectF(78, 2, self.width() - 90, 22),
                         Qt.AlignmentFlag.AlignLeft, "搜索者初始位置示意图")

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        position = event.position()
        nearest = None
        distance = 12.0
        for index, point in enumerate(self.domain.positions):
            mapped = self._map(point["longitude"], point["latitude"])
            current = ((mapped.x() - position.x()) ** 2 + (mapped.y() - position.y()) ** 2) ** 0.5
            if current < distance:
                nearest, distance = index, current
        if nearest is not None:
            self.point_clicked.emit(nearest)

    def save_png(self, path):
        width, height = max(800, self.width()), max(460, self.height())
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        image.fill(QColor("#061b2b"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(72, 30, width - 94, height - 75)
        painter.fillRect(image.rect(), QColor("#061b2b"))
        painter.setPen(QPen(QColor("#24536a"), 1)); painter.setBrush(QColor("#08283b")); painter.drawRect(rect)
        painter.setPen(QPen(QColor(40, 100, 125, 100), 1, Qt.PenStyle.DotLine))
        for index in range(6):
            x = rect.left() + rect.width() * index / 5
            y = rect.top() + rect.height() * index / 5
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QColor("#c5eafa")); painter.setFont(QFont("Microsoft YaHei", 11))
        painter.drawText(QRectF(8, 4, width - 16, 22), Qt.AlignmentFlag.AlignLeft,
                         f"Searcher {self.display_searcher + 1} 初始位置二维切片")
        painter.drawText(QRectF(rect.left(), rect.bottom() + 4, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "经度 (°)")
        points = self.domain.positions
        xs = [p["longitude"] for p in points]; ys = [p["latitude"] for p in points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        def mapped(point):
            return QPointF(rect.left() + (point["longitude"]-x0)/max(x1-x0,1e-12)*rect.width(),
                           rect.bottom() - (point["latitude"]-y0)/max(y1-y0,1e-12)*rect.height())
        painter.setPen(Qt.PenStyle.NoPen)
        for index, point in enumerate(points):
            color = self._color_for_index(index) if self.truth else QColor("#456276")
            painter.setBrush(color); painter.drawEllipse(mapped(point), 5, 5)
        if not self.truth and self.search_state is not None:
            painter.setBrush(QColor("#67e8f9")); painter.drawEllipse(mapped(points[self.search_state[self.display_searcher]]), 9, 9)
        painter.end()
        return image.save(str(path))

    def save_png(self, path):
        width, height = max(800, self.width()), max(460, self.height())
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        image.fill(QColor("#061b2b"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(72, 30, width - 94, height - 75)
        painter.fillRect(image.rect(), QColor("#061b2b"))
        painter.setPen(QPen(QColor("#24536a"), 1)); painter.setBrush(QColor("#08283b")); painter.drawRect(rect)
        painter.setPen(QPen(QColor(40, 100, 125, 100), 1, Qt.PenStyle.DotLine))
        for index in range(6):
            x = rect.left() + rect.width() * index / 5
            y = rect.top() + rect.height() * index / 5
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QColor("#c5eafa")); painter.setFont(QFont("Microsoft YaHei", 11))
        painter.drawText(QRectF(8, 4, width - 16, 22), Qt.AlignmentFlag.AlignLeft,
                         f"Searcher {self.display_searcher + 1} 初始位置二维切片")
        painter.drawText(QRectF(rect.left(), rect.bottom() + 4, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "经度 (°)")
        points = self.domain.positions
        xs = [p["longitude"] for p in points]; ys = [p["latitude"] for p in points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        def mapped(point):
            return QPointF(rect.left() + (point["longitude"]-x0)/max(x1-x0,1e-12)*rect.width(),
                           rect.bottom() - (point["latitude"]-y0)/max(y1-y0,1e-12)*rect.height())
        painter.setPen(Qt.PenStyle.NoPen)
        for index, point in enumerate(points):
            color = self._color_for_index(index) if self.truth else QColor("#456276")
            painter.setBrush(color); painter.drawEllipse(mapped(point), 5, 5)
        if not self.truth and self.search_state is not None:
            painter.setBrush(QColor("#67e8f9")); painter.drawEllipse(mapped(points[self.search_state[self.display_searcher]]), 9, 9)
        painter.end()
        return image.save(str(path))

    def save_png(self, path):
        """Render a standalone compact result image without requiring visibility."""
        width = max(800, self.width())
        height = max(460, self.height())
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        image.fill(QColor("#061b2b"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(0, 0, width, height, QColor("#061b2b"))
        rect = QRectF(62, 26, width - 86, height - 70)
        painter.setPen(QPen(QColor("#24536a"), 1))
        painter.setBrush(QColor("#08283b"))
        painter.drawRect(rect)
        x0, x1, y0, y1 = self._bounds()

        def map_point(longitude, latitude):
            return QPointF(
                rect.left() + (longitude - x0) / max(x1 - x0, 1e-12) * rect.width(),
                rect.bottom() - (latitude - y0) / max(y1 - y0, 1e-12) * rect.height(),
            )

        painter.setPen(QPen(QColor(40, 100, 125, 100), 1, Qt.PenStyle.DotLine))
        for index in range(6):
            x = rect.left() + rect.width() * index / 5
            y = rect.top() + rect.height() * index / 5
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setPen(QColor("#c5eafa"))
        painter.setFont(QFont("Microsoft YaHei", 11))
        painter.drawText(QRectF(78, 2, width - 90, 22), Qt.AlignmentFlag.AlignLeft,
                         "场景3 · 搜索过程结果")
        painter.drawText(QRectF(rect.left(), rect.bottom() + 6, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "经度 (°) / 纬度 (°)")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#456276"))
        for point in self.domain.positions:
            painter.drawEllipse(map_point(point["longitude"], point["latitude"]), 3, 3)
        if self.boundary_pair:
            for state, color in ((self.boundary_pair[0], QColor("#34d399")),
                                 (self.boundary_pair[1], QColor("#f87171"))):
                coords = self.domain.state_to_coordinates(state)
                p = map_point(coords[0], coords[1])
                painter.setBrush(color); painter.drawEllipse(p, 7, 7)
        if self.current_state:
            coords = self.domain.state_to_coordinates(self.current_state)
            for index, offset in enumerate(range(0, 6, 2)):
                p = map_point(coords[offset], coords[offset + 1])
                painter.setBrush(self.COLORS[index]); painter.drawEllipse(p, 8, 8)
                painter.setPen(self.COLORS[index]); painter.drawText(p + QPointF(9, 4), f"Searcher {index + 1}")
        painter.end()
        return image.save(str(path))


class DecisionSlicePlot(QWidget):
    """Two-dimensional slice of the six-dimensional three-searcher space."""

    point_clicked = pyqtSignal(int)
    COLORS = (QColor("#67e8f9"), QColor("#f59e0b"), QColor("#c084fc"))

    def __init__(self, domain, *, truth=False, parent=None):
        super().__init__(parent)
        self.domain = domain
        self.truth = truth
        self.display_searcher = 0
        self.fixed_state = (0, 1, 2)
        self.search_state = None
        self.boundary_pair = None
        self.mark_fixed = False
        self.setMinimumHeight(420)
        self.observed = {}
        self.setMouseTracking(True)

    def set_slice(self, display_searcher, fixed_state):
        self.display_searcher = int(display_searcher)
        self.fixed_state = tuple(fixed_state)
        self.update()

    def set_search_state(self, state=None, boundary_pair=None):
        self.search_state = tuple(state) if state is not None else None
        self.boundary_pair = boundary_pair
        self.update()

    def _rect(self, width=None, height=None):
        width = self.width() if width is None else width
        height = self.height() if height is None else height
        return QRectF(94, 30, max(1, width - 144), max(1, height - 94))

    def _points_for_searcher(self):
        return [
            (index, self.domain.positions[index])
            for index in self.domain.position_indices[self.display_searcher]
        ]

    def _visible_points(self):
        return self._points_for_searcher()

    def _map(self, point, rect=None):
        rect = self._rect() if rect is None else rect
        points = self.domain.positions
        xs = [p["longitude"] for p in points]
        ys = [p["latitude"] for p in points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        return QPointF(rect.left() + (point["longitude"] - x0) / max(x1-x0, 1e-12) * rect.width(),
                       rect.bottom() - (point["latitude"] - y0) / max(y1-y0, 1e-12) * rect.height())

    def _state_for_index(self, index):
        state = list(self.fixed_state)
        state[self.display_searcher] = index
        return tuple(state)

    def _color_for_index(self, index):
        state = self._state_for_index(index)
        if state not in self.domain.state_labels:
            return QColor("#a67549" if self.domain.is_valid_state(state) else "#536372")
        label = self.domain.state_labels[state] if self.truth else self.observed.get(state)
        return QColor({0: "#347fdf", 1: "#f14b9a"}.get(label, "#324e61"))

    def in_slice(self, state):
        return all(state[i] == self.fixed_state[i] for i in range(3) if i != self.display_searcher)

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            self._draw(painter, self.width(), self.height())
        finally:
            painter.end()

    def _draw(self, painter, width, height, *, only_critical_zero=False, critical_label=0,
              export_style=False):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(0, 0, width, height, QColor("#061b2b"))
        rect = self._rect(width, height - 48 if export_style else height)
        painter.setPen(QPen(QColor("#24536a"), 1))
        painter.setBrush(QColor("#08283b"))
        painter.drawRect(rect)
        painter.setFont(QFont("Microsoft YaHei", 9))
        painter.setPen(QColor("#9bd7ee"))
        axis_name = f"搜索者{self.display_searcher + 1}　经度 (°) × 纬度 (°)"
        painter.drawText(QRectF(8, 4, width - 16, 22), Qt.AlignmentFlag.AlignLeft, axis_name)
        painter.drawText(QRectF(rect.left(), rect.bottom() + 22, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "经度 (°)")
        painter.save(); painter.translate(18, rect.center().y()); painter.rotate(-90)
        painter.drawText(QRectF(-rect.height()/2, -12, rect.height(), 22), Qt.AlignmentFlag.AlignCenter, "纬度 (°)")
        painter.restore()
        # Fine minor grid; retain the existing major ticks and labels.
        if export_style:
            painter.setPen(QPen(QColor(40, 100, 125, 85), 0.6, Qt.PenStyle.DotLine))
            for minor in range(1, 41):
                x = rect.left() + rect.width() * minor / 40
                y = rect.top() + rect.height() * minor / 40
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        for index in range(6):
            x = rect.left() + rect.width() * index / 5
            y = rect.top() + rect.height() * index / 5
            painter.setPen(QPen(QColor(40, 100, 125, 100), 1, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            if index % 2 == 0 or index == 5:
                xs = [p["longitude"] for p in self.domain.positions]
                ys = [p["latitude"] for p in self.domain.positions]
                lon = min(xs) + (max(xs) - min(xs)) * index / 5
                lat = max(ys) - (max(ys) - min(ys)) * index / 5
                painter.setPen(QColor("#9bd7ee"))
                painter.drawText(QRectF(x - 50, rect.bottom() + 6, 100, 19),
                                 Qt.AlignmentFlag.AlignCenter, f"{lon:.6f}")
                painter.drawText(QRectF(0, y - 9, rect.left() - 4, 18),
                                 Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{lat:.6f}")

        visible_points = self._points_for_searcher()
        if only_critical_zero:
            visible_points = [(index, point) for index, point in visible_points
                              if self.observed.get(self._state_for_index(index)) == critical_label]
        for index, point in visible_points:
            color = QColor("#347fdf" if critical_label == 0 else "#f14b9a") if only_critical_zero else self._color_for_index(index)
            painter.setPen(Qt.PenStyle.NoPen); painter.setBrush(color)
            painter.drawEllipse(self._map(point, rect), 5 if self.truth else 4, 5 if self.truth else 4)

        if not only_critical_zero and not self.truth and self.search_state is not None and self.in_slice(self.search_state):
            current = self.search_state[self.display_searcher]
            p = self._map(self.domain.positions[current], rect)
            painter.setPen(QPen(QColor("#67e8f9"), 2)); painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(p, 10, 10)
        if not only_critical_zero and not self.truth and self.boundary_pair:
            for side, color in (("target_side", "#facc63"), ("opposite_side", "#e0f2fe")):
                state = self.boundary_pair[side]["state_index"]
                if self.in_slice(state):
                    p = self._map(self.domain.positions[state[self.display_searcher]], rect)
                    painter.setPen(QPen(QColor(color), 2))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(p, 8, 8)

        painter.setPen(QColor("#b7d7e7"))
        painter.setFont(QFont("Microsoft YaHei", 8))
        for _, point in visible_points:
            p = self._map(point, rect)
            dx = 14 if p.x() < rect.center().x() else -46
            dy = 9 if p.y() <= rect.top()+1 else -25 if p.y() >= rect.bottom()-1 else -9
            painter.drawText(QRectF(p.x()+dx, p.y()+dy, 32, 18),
                             Qt.AlignmentFlag.AlignCenter, point["point_id"])

        # Draw fixed searchers last so stars remain visible over points/labels.
        if not export_style or self.mark_fixed:
            for searcher, index in enumerate(self.fixed_state):
                if searcher == self.display_searcher:
                    continue
                point = self._map(self.domain.positions[index], rect)
                vertices = []
                for corner in range(10):
                    angle = -math.pi / 2 + corner * math.pi / 5
                    radius = 11 if corner % 2 == 0 else 4.5
                    vertices.append(point + QPointF(radius * math.cos(angle), radius * math.sin(angle)))
                painter.setPen(QPen(QColor("#e8f6ff"), 1))
                painter.setBrush(self.COLORS[searcher])
                painter.drawPolygon(QPolygonF(vertices))
                text = f"固定 UUV{searcher + 1}：{self.domain.positions[index]['point_id']}"
                label_width = painter.fontMetrics().horizontalAdvance(text) + 12
                x = max(rect.left() + 3, min(point.x() + 14, rect.right() - label_width - 3))
                y = max(rect.top() + 5, point.y() - 30 - searcher * 22)
                box = QRectF(x, y, label_width, 20)
                painter.setPen(QPen(self.COLORS[searcher], 0.7))
                painter.setBrush(QColor("#061b2b"))
                painter.drawRoundedRect(box, 3, 3)
                painter.drawLine(point, box.bottomLeft())
                painter.setPen(self.COLORS[searcher])
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

        if not export_style:
            return

        entries = ([("#347fdf" if critical_label == 0 else "#f14b9a",
                     f"本次找到的关键场景（结果{critical_label}）")]
                   if only_critical_zero else
                   [("#347fdf", "结果0（失败）"), ("#f14b9a", "结果1（成功）")])
        if not self.truth and not only_critical_zero:
            entries.append(("#324e61", "未调用"))
        fixed_entries = [
            (self.COLORS[searcher].name(),
             f"固定 UUV{searcher + 1} {self.domain.positions[index]['point_id']}："
             f"经度 {self.domain.positions[index]['longitude']:.8f}°，"
             f"纬度 {self.domain.positions[index]['latitude']:.8f}°")
            for searcher, index in enumerate(self.fixed_state)
            if searcher != self.display_searcher
        ]
        painter.setFont(QFont("Microsoft YaHei", 8))
        metrics = painter.fontMetrics()
        legend_width = max(metrics.horizontalAdvance(text) for _, text in entries) + 36
        legend_height = len(entries) * 20 + 12
        legend = QRectF(rect.right() - legend_width - 18, rect.top() + 28,
                        legend_width, legend_height)
        painter.setPen(QPen(QColor("#54758b"), 1))
        painter.setBrush(QColor("#061b2b"))
        painter.drawRect(legend)
        for entry_index, (color, text) in enumerate(entries):
            cursor = legend.left() + 12
            y = legend.top() + 16 + entry_index * 20
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
            painter.drawEllipse(QPointF(cursor + 4, y), 4, 4)
            painter.setPen(QColor("#c5eafa"))
            painter.drawText(QPointF(cursor + 14, y + 4), text)
        for row, (color, text) in enumerate(fixed_entries):
            painter.setPen(QColor(color))
            painter.drawText(QPointF(rect.left(), height - 35 + row * 20), text)

    def mouseMoveEvent(self, event):
        from PyQt6.QtWidgets import QToolTip
        for _, pt in self._points_for_searcher():
            if (self._map(pt) - event.position()).manhattanLength() < 13:
                QToolTip.showText(event.globalPosition().toPoint(),
                                  f"{pt['point_id']}  经度 {pt['longitude']}°  纬度 {pt['latitude']}°", self)
                return
        QToolTip.hideText()

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        position = event.position(); nearest = None; distance = 13.0
        for index, point in self._points_for_searcher():
            mapped = self._map(point)
            current = ((mapped.x()-position.x())**2 + (mapped.y()-position.y())**2) ** 0.5
            if current < distance:
                nearest, distance = index, current
        if nearest is not None:
            self.point_clicked.emit(nearest)

    def save_png(self, path, *, mark_fixed=False, only_critical_zero=False,
                 critical_label=0, export_style=False):
        """Save the live plot by default; use export_style for annotated slices."""
        if export_style:
            width, height = max(800, self.width()), max(460, self.height())
        else:
            width, height = max(1, self.width()), max(1, self.height())
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        painter = QPainter(image)
        previous_mark_fixed = self.mark_fixed
        self.mark_fixed = bool(mark_fixed)
        try:
            self._draw(painter, width, height, only_critical_zero=only_critical_zero,
                       critical_label=critical_label, export_style=export_style)
        finally:
            self.mark_fixed = previous_mark_fixed
            painter.end()
        return image.save(str(path))

    def save_uuv_positions_png(self, path, state):
        """Save all three UUV positions in the current state with their IDs."""
        coordinates = self.domain.state_to_coordinates(state)
        ids = self.domain.state_to_position_ids(state)
        xs = [point["longitude"] for point in self.domain.positions]
        ys = [point["latitude"] for point in self.domain.positions]
        x_span = max(1e-12, max(xs) - min(xs))
        y_span = max(1e-12, max(ys) - min(ys))
        plot_width = 1100
        plot_height = max(360, round(plot_width * y_span / x_span))
        width, height = plot_width + 120, plot_height + 100
        image = QImage(width, height, QImage.Format.Format_ARGB32)
        image.fill(QColor("#061b2b"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(65, 28, plot_width, plot_height)
        painter.setPen(QPen(QColor("#24536a"), 1))
        painter.setBrush(QColor("#08283b"))
        painter.drawRect(rect)

        def mapped(longitude, latitude):
            return QPointF(
                rect.left() + (longitude - min(xs)) / x_span * rect.width(),
                rect.bottom() - (latitude - min(ys)) / y_span * rect.height(),
            )

        painter.setPen(QPen(QColor(40, 100, 125, 100), 1, Qt.PenStyle.DotLine))
        for index in range(6):
            x = rect.left() + rect.width() * index / 5
            y = rect.top() + rect.height() * index / 5
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        painter.setFont(QFont("Microsoft YaHei", 11))
        painter.setPen(QColor("#c5eafa"))
        painter.drawText(QRectF(8, 3, width - 16, 22), Qt.AlignmentFlag.AlignLeft,
                         "场景3 · 当前三个 UUV 位置")
        painter.drawText(QRectF(rect.left(), rect.bottom() + 5, rect.width(), 22),
                         Qt.AlignmentFlag.AlignCenter, "经度 (°)")

        for index in range(3):
            point = mapped(coordinates[index * 2], coordinates[index * 2 + 1])
            color = self.COLORS[index]
            painter.setBrush(color)
            painter.setPen(QPen(color, 2))
            painter.drawEllipse(point, 9, 9)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(point + QPointF(13, 4), f"UUV{index + 1}：{ids[index]}")
        painter.end()
        return image.save(str(path))
