"""A cell is always a grid index. Only the truth panel reads unqueried labels."""

from PyQt6.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

BLUE, PINK = "#347fe9", "#f45192"
BLOCKED, EMPTY = "#536274", "#0c2b43"
GOLD, GREEN = "#ffce59", "#54ffc1"


class GridPlot(QWidget):
    picked = pyqtSignal(object)

    def __init__(self, domain, truth=False):
        super().__init__()
        self.truth = truth
        self.setMinimumHeight(420)
        self.setMinimumWidth(370)
        self.setMouseTracking(True)
        self.static_targets = []
        self.static_regions = []
        self.result_highlights = []
        self.result_regions = []
        self.recommendation_rectangles = []
        self.physical_aspect = False
        self.result_legend = False
        self.result_legend_entries = []
        self.set_domain(domain)

    def set_static_targets(self, targets):
        self.static_targets = list(targets or [])
        self.update()

    def set_static_regions(self, regions):
        self.static_regions = list(regions or [])
        self.update()

    def set_result_highlights(self, points):
        self.result_highlights = list(points or [])
        self.update()

    def set_result_regions(self, regions):
        self.result_regions = list(regions or [])
        self.update()

    def set_physical_aspect(self, enabled=True):
        self.physical_aspect = bool(enabled)
        self.update()

    def set_result_legend(self, enabled=True):
        if isinstance(enabled, (list, tuple)):
            self.result_legend = True
            self.result_legend_entries = list(enabled)
        else:
            self.result_legend = bool(enabled)
        self.update()

    def set_domain(self, domain):
        self.d = domain
        self.nx, self.ny = domain.shape
        self.titles = [f"{v['display_name']} ({v['unit']})" for v in domain.info["dimensions"]]
        if domain.geographic:
            self.titles = ["经度 (°)", "纬度 (°)"]
        self.base = QImage(self.nx, self.ny, QImage.Format.Format_RGB32)
        self.base.fill(QColor(BLOCKED))
        for i, j in domain.valid:
            color = (BLUE, PINK)[domain._labels[i, j]] if self.truth else EMPTY
            self.base.setPixelColor(i, self.ny - 1 - j, QColor(color))
        self.clear()

    def clear(self):
        self.recommendation_rectangles = []
        self.layer = self.base.copy()
        self.path = []
        self.labels = {}
        self.pair = None
        self.last = None
        self.origin = None
        self.show_last = True
        self.target = 0
        self.update()

    def add(self, events, target):
        self.target = target
        for e in events:
            i, j = e["index"]
            v = e["binary_result"]
            self.labels[i, j] = v
            color = (BLUE, PINK)[v] if v == target else ("#275798", "#ac406d")[v]
            self.layer.setPixelColor(i, self.ny - 1 - j, QColor(color))
            if e["stage"] == "rl":
                self.path.append(e)
            else:
                self.last = (i, j)
                if e["source"] == "initial":
                    self.origin = self.last
        self.update()

    def area(self):
        left = (
            max(self.fontMetrics().horizontalAdvance(f"{v:.9g}") for v in self.d.display_axes[1])
            + 14
        )
        rect = QRectF(left, 29, max(1, self.width() - left - 21), max(1, self.height() - 78))
        if self.physical_aspect:
            axes = self.d.model_axes
            x_span = abs(float(axes[0][-1]) - float(axes[0][0])) if axes[0] else 0
            y_span = abs(float(axes[1][-1]) - float(axes[1][0])) if axes[1] else 0
            if x_span > 0 and y_span > 0:
                desired = x_span / y_span
                current = rect.width() / rect.height()
                if current > desired:
                    width = rect.height() * desired
                    rect.setX(rect.left() + (rect.width() - width) / 2)
                    rect.setWidth(width)
                else:
                    height = rect.width() / desired
                    rect.setY(rect.top() + (rect.height() - height) / 2)
                    rect.setHeight(height)
        return rect

    def center(self, p):
        box = self.area_rect
        return QPointF(
            box.left() + (p[0] + 0.5) * box.width() / self.nx,
            box.bottom() - (p[1] + 0.5) * box.height() / self.ny,
        )

    def index_at(self, event):
        r = self.area()
        p = event.position()
        if r.contains(p):
            return (
                min(self.nx - 1, int((p.x() - r.left()) * self.nx / r.width())),
                min(self.ny - 1, int((r.bottom() - p.y()) * self.ny / r.height())),
            )

    def mousePressEvent(self, event):
        p = self.index_at(event)
        if p is not None and event.button() == Qt.MouseButton.LeftButton:
            self.picked.emit(p)

    def mouseMoveEvent(self, event):
        p = self.index_at(event)
        if p is None:
            self.setToolTip("")
            return
        label = (self.d._labels if self.truth else self.labels).get(p)
        text = [
            f"{title} = {axis[i]:.12g}"
            for title, axis, i in zip(self.titles, self.d.display_axes, p)
        ]
        if p not in self.d.mask:
            text.append("不可行")
        elif label is not None:
            text.append(f"结果 {label}")
        self.setToolTip("　".join(text))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#061a2b"))
        r = self.area_rect = self.area()
        painter.drawImage(r, self.layer)
        center = Qt.AlignmentFlag.AlignCenter
        for dim, axis in enumerate(self.d.display_axes):
            n = len(axis)
            ticks = min(n, 5)
            painter.setPen(QPen(QColor(158, 205, 228, 45), 1, Qt.PenStyle.DotLine))
            stride = max(1, round(10*n/(r.height() if dim else r.width())))
            for i in range(stride, n-1, stride):
                point = self.center((i, i))
                if dim:
                    painter.drawLine(QPointF(r.left(), point.y()), QPointF(r.right(), point.y()))
                else:
                    painter.drawLine(QPointF(point.x(), r.top()), QPointF(point.x(), r.bottom()))
            for k in range(ticks):
                idx = round(k * (n - 1) / max(1, ticks - 1))
                pos = self.center((idx, idx))
                painter.setPen(QPen(QColor(169, 216, 241, 55), 1))
                if dim:
                    painter.drawLine(QPointF(r.left(), pos.y()), QPointF(r.right(), pos.y()))
                    rect = QRectF(0, pos.y() - 10, r.left() - 6, 20)
                else:
                    painter.drawLine(QPointF(pos.x(), r.top()), QPointF(pos.x(), r.bottom()))
                    span = self.fontMetrics().horizontalAdvance(f"{axis[idx]:.9g}") + 6
                    rect = QRectF(
                        min(self.width() - span, max(0, pos.x() - span / 2)),
                        r.bottom() + 3,
                        span,
                        20,
                    )
                painter.setPen(QColor("#7c9bb0"))
                if dim:
                    painter.drawLine(QPointF(r.left()-4,pos.y()), QPointF(r.left(),pos.y()))
                else:
                    painter.drawLine(QPointF(pos.x(),r.bottom()), QPointF(pos.x(),r.bottom()+4))
                painter.drawText(rect, (Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter) if dim else center, f"{axis[idx]:.9g}")
        painter.setPen(QColor("#7c9bb0"))
        painter.drawLine(r.topLeft(), r.bottomLeft())
        painter.drawLine(r.bottomLeft(), r.bottomRight())
        painter.setPen(QColor("#90e6fa"))
        painter.drawText(
            QRectF(8, 3, self.width() - 16, 22), Qt.AlignmentFlag.AlignLeft, self.titles[1]
        )
        painter.drawText(QRectF(r.left(), r.bottom() + 23, r.width(), 22), center, self.titles[0])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#b7e3db"), 1.5, Qt.PenStyle.DashLine))
        for number, rectangle in enumerate(self.recommendation_rectangles, 1):
            box = QRectF(self.center((rectangle['row_min'], rectangle['col_max'])),
                         self.center((rectangle['row_max'], rectangle['col_min']))).normalized()
            painter.drawRect(box)
        if self.result_regions:
            cell_w = r.width() / self.nx
            cell_h = r.height() / self.ny
            for region, label in self.result_regions:
                if not region:
                    continue
                painter.setBrush(QColor(244, 81, 146, 72))
                painter.setPen(Qt.PenStyle.NoPen)
                for i, j in region:
                    cell = QRectF(
                        r.left() + i * cell_w,
                        r.bottom() - (j + 1) * cell_h,
                        cell_w + 0.5,
                        cell_h + 0.5,
                    )
                    painter.drawRect(cell)
                painter.setPen(QPen(QColor("#73c7ff"), 2))
                for i, j in region:
                    x0 = r.left() + i * cell_w
                    x1 = x0 + cell_w
                    y1 = r.bottom() - j * cell_h
                    y0 = y1 - cell_h
                    if (i - 1, j) not in region:
                        painter.drawLine(QPointF(x0, y0), QPointF(x0, y1))
                    if (i + 1, j) not in region:
                        painter.drawLine(QPointF(x1, y0), QPointF(x1, y1))
                    if (i, j - 1) not in region:
                        painter.drawLine(QPointF(x0, y1), QPointF(x1, y1))
                    if (i, j + 1) not in region:
                        painter.drawLine(QPointF(x0, y0), QPointF(x1, y0))
                painter.setBrush(QColor("#347fe9"))
                painter.setPen(Qt.PenStyle.NoPen)
                for state in region:
                    painter.drawEllipse(self.center(state), 3.5, 3.5)
                if label:
                    average = (
                        sum(self.center(state).x() for state in region) / len(region),
                        sum(self.center(state).y() for state in region) / len(region),
                    )
                    painter.setPen(QColor("#73c7ff"))
                    painter.drawText(QRectF(average[0] - 55, average[1] - 12, 110, 24), center, label)
                painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.static_regions:
            axes = self.d.model_axes
            x_span = abs(float(axes[0][-1]) - float(axes[0][0])) if axes[0] else 0
            y_span = abs(float(axes[1][-1]) - float(axes[1][0])) if axes[1] else 0
            for state, label, radius in self.static_regions:
                if not (0 <= state[0] < self.nx and 0 <= state[1] < self.ny):
                    continue
                point = self.center(state)
                rx = float(radius) * r.width() / x_span if x_span else 0
                ry = float(radius) * r.height() / y_span if y_span else 0
                painter.setBrush(QColor("#ffd166"))
                painter.setPen(QPen(QColor("#fff4bf"), 2))
                painter.drawPolygon(QPolygonF((
                    point + QPointF(0, -9), point + QPointF(9, 0),
                    point + QPointF(0, 9), point + QPointF(-9, 0),
                )))
                painter.drawText(
                    QRectF(point.x() + 9, point.y() - 13, 160, 24),
                    label,
                )
        for state, label in self.result_highlights:
            if not (0 <= state[0] < self.nx and 0 <= state[1] < self.ny):
                continue
            point = self.center(state)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#f4fbff"), 2))
            painter.drawEllipse(point, 8, 8)
            painter.setPen(QColor("#f4fbff"))
            painter.drawText(QRectF(point.x() + 10, point.y() - 12, 100, 22), str(label))
        for state, label in self.static_targets:
            if not (0 <= state[0] < self.nx and 0 <= state[1] < self.ny):
                continue
            point = self.center(state)
            painter.setPen(QPen(QColor("#ffd166"), 2.5))
            painter.drawLine(point + QPointF(-7, -7), point + QPointF(7, 7))
            painter.drawLine(point + QPointF(-7, 7), point + QPointF(7, -7))
            painter.setPen(QColor("#ffe7a3"))
            painter.drawText(QRectF(point.x() + 9, point.y() - 13, 100, 24), label)
        if self.result_legend:
            entries = self.result_legend_entries or (
                (PINK, "粉点  成功"),
                (BLUE, "蓝点  失败"),
                (BLOCKED, "灰色  不可行"),
            )
            width = 150
            height = 10 + len(entries) * 14
            box = QRectF(max(r.left() + 5, r.right() - width - 5), r.top() + 5, width, height)
            painter.setBrush(QColor(255, 255, 255, 155))
            painter.setPen(QPen(QColor(255, 255, 255, 190), 1))
            painter.drawRoundedRect(box, 5, 5)
            for row, (color, text) in enumerate(entries):
                y = box.top() + 10 + row * 14
                painter.setBrush(QColor(color))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(box.left() + 10, y), 3, 3)
                painter.setPen(QColor("#173247"))
                painter.drawText(QRectF(box.left() + 18, y - 8, 102, 16), text)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        previous = None
        for e in self.path:
            pos = self.center(e["index"])
            painter.setPen(QPen(QColor(GREEN), 2))
            if previous is not None and e["source"] == "move":
                painter.setPen(QPen(QColor("#54cfff"), 2))
                painter.drawLine(previous, pos)
            if previous is None:
                painter.drawRect(QRectF(pos.x() - 7, pos.y() - 7, 14, 14))
            if e["source"] == "global":
                painter.setPen(QPen(QColor("#ffad51"), 2))
                painter.drawEllipse(pos, 5, 5)
            if e["source"] == "refine":
                painter.setPen(QPen(QColor("#ddabff"), 2))
            painter.drawEllipse(pos, 3, 3)
            previous = pos
        if self.path:
            end = self.center(self.path[-1]["index"])
            diamond = QPolygonF([
                QPointF(end.x(), end.y() - 9),
                QPointF(end.x() + 9, end.y()),
                QPointF(end.x(), end.y() + 9),
                QPointF(end.x() - 9, end.y()),
            ])
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#64748b"), 4))
            painter.drawPolygon(diamond)
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawPolygon(diamond)
        if self.last and self.show_last:
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.drawEllipse(self.center(self.last), 6, 6)
        if self.pair:
            a, b = map(self.center, self.pair)
            # Separate callouts even when the two cells are only a few pixels apart.
            horizontal = abs(a.x() - b.x()) >= abs(a.y() - b.y())
            for v, pos in enumerate((a, b)):
                other = (a, b)[1 - v]
                dx = (1 if pos.x() > other.x() else -1) * 22 if horizontal else 0
                dy = 0 if horizontal else (1 if pos.y() > other.y() else -1) * 22
                x = max(14, min(self.width() - 14, pos.x() + dx))
                y = max(14, min(self.height() - 14, pos.y() + dy))
                if abs(x - pos.x()) + abs(y - pos.y()) < 14:
                    if horizontal:
                        y += 22 if pos.y() < r.center().y() else -22
                    else:
                        x += 22 if pos.x() < r.center().x() else -22
                painter.setPen(QPen(QColor(GOLD if v == self.target else "#e1f5ff"), 2))
                painter.drawLine(pos, QPointF(x, y))
                painter.setBrush(QColor("#062137"))
                box = QRectF(x - 10, y - 10, 20, 20)
                if v:
                    painter.drawEllipse(box)
                else:
                    painter.drawRoundedRect(box, 3, 3)
                painter.drawText(box, center, str(v))
        if self.origin is not None:
            center = self.center(self.origin)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for color, width in (("#031426", 5), (GOLD, 3)):
                painter.setPen(QPen(QColor(color), width))
                painter.drawEllipse(center, 10, 10)
        painter.end()
