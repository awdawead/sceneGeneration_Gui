"""Orthographic view of one discrete slice, using the same Qt renderer as 2D."""

from math import cos, radians, sin

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from .point_details import PickCanvas


class VolumeCanvas(PickCanvas):
    def __init__(self, search):
        super().__init__()
        self.setMinimumHeight(122)
        self.search = search
        self.nodes = {}
        self.drag = None
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.update)
        self.setToolTip("左键拖动旋转 · 滚轮缩放 · 双击重置视角")
        self.reset_view()

    def configure(self, nodes, ticks, size, alpha):
        self.area, self.opacity = size, alpha
        if nodes != self.nodes or ticks != self.ticks:
            self.nodes, self.ticks = nodes, ticks
            self.reset_view()

    def reset_view(self):
        self.elev, self.azim, self.zoom = 24, -60, 1
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.press = event.position()
            self.drag = self.press
            self.rotated = False
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            if not self.rotated and (event.position()-self.press).manhattanLength() < 5:
                return
            self.rotated = True
            delta = event.position() - self.drag
            self.drag = event.position()
            self.azim -= delta.x() * 0.5
            self.elev = min(89, max(-89, self.elev + delta.y() * 0.5))
            self.update()

    def mouseReleaseEvent(self, event):
        if (self.drag is not None and not self.rotated and self._plot_rect().contains(event.position())
                and (event.position()-self.press).manhattanLength()<5):
            self.pick(event.position(), max(7,self.area**.5))
        self.drag = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        self.reset_view()

    def wheelEvent(self, event):
        self.zoom = min(5, max(0.4, self.zoom * 1.13 ** (event.angleDelta().y() / 120)))
        self.update()
        event.accept()

    def schedule(self, labels, path, origin, latest, boundary):
        # All records remain on the page. Coalesce only repaints, never worker events.
        self.pending = labels, path, origin, latest, boundary
        if not self.timer.isActive():
            self.timer.start(60 if self.search else 0)

    def _plot_rect(self):
        if self.height() < 260:
            return QRectF(112, 0, self.width()-292, self.height())
        return QRectF(0, 0, self.width(), self.height()-48)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#061a2b"))
        if not self.nodes:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        a, e = radians(self.azim), radians(self.elev)
        plot = self._plot_rect()
        side = max(1, min(plot.width(), plot.height()) - 16) / 1.74 * self.zoom
        center = plot.center()
        vectors = [
            QPointF(-sin(a), cos(a) * sin(e)) * side,
            QPointF(cos(a), sin(a) * sin(e)) * side,
            QPointF(0, -cos(e)) * side,
        ]
        base = center - sum(vectors, QPointF()) * 0.5
        axes = []
        for v, (_, values) in zip(vectors, self.ticks):
            n = len(values)
            axes.append([v * (i / (n - 1) if n > 1 else 0.5) for i in range(n)])
        pts = {
            state: base + axes[0][i] + axes[1][j] + axes[2][k]
            for state, (i, j, k) in self.nodes.items()
        }
        painter.save()
        painter.setClipRect(plot)
        self._frame(painter, base, vectors)
        labels, path, origin, latest, boundary = self.pending
        groups = {None: QPolygonF(), 0: QPolygonF(), 1: QPolygonF()}
        for state, point in pts.items():
            groups[labels.get(state)].append(point)
        colors = {None: "#516779", 0: "#347de0", 1: "#f25499"}
        radius = self.area**0.5 * min(1, side / 170)
        for label, group in groups.items():
            color = QColor(colors[label])
            color.setAlphaF(self.opacity if label is not None else 0.6)
            pen = QPen(color)
            pen.setWidthF(min(2.6, 2*radius) if label is None else 2 * radius)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(group)
        if self.search:
            self._markers(painter, pts, labels, path, origin, latest, boundary, radius, colors)
        self.highlight(painter, pts)
        painter.restore()
        self._axis_key(painter, vectors, side)

    def _markers(self, painter, pts, labels, path, origin, latest, boundary, radius, colors):
        painter.setPen(QPen(QColor("#48def7"), 2))
        # Use consecutive events before filtering, and adjacency in the applied grid.
        for u, v in zip(path, path[1:]):
            if (
                u in pts
                and v in pts
                and sum(abs(i - j) for i, j in zip(self.nodes[u], self.nodes[v])) == 1
            ):
                painter.drawLine(pts[u], pts[v])
        pair = (boundary or {}).get("boundary_pair") or {}
        for key in ("target_side", "opposite_side"):
            if key not in pair:
                continue
            state = tuple(pair[key]["state_index"])
            if state in pts and state in labels:
                painter.setPen(QPen(QColor("white"), 1.5))
                painter.setBrush(QColor(colors[labels[state]]))
                painter.drawPolygon(
                    QPolygonF(
                        [
                            pts[state] + QPointF(x, y) * (radius + 3)
                            for x, y in [(1, 0), (0, 1), (-1, 0), (0, -1)]
                        ]
                    )
                )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        r = radius + 6
        if path and path[0] in pts:
            painter.setPen(QPen(QColor("#39edac"), 2))
            painter.drawRect(QRectF(pts[path[0]] - QPointF(r, r), pts[path[0]] + QPointF(r, r)))
        if path and path[-1] in pts:
            painter.setPen(QPen(QColor("white"), 2))
            painter.drawEllipse(pts[path[-1]], r - 1, r - 1)
        if origin in pts:
            painter.setPen(QPen(QColor("#ffd166"), 2))
            painter.drawEllipse(pts[origin], r + 3, r + 3)
        if origin is not None and latest in pts:
            painter.setPen(QPen(QColor("white"), 2))
            for d in (QPointF(6, 0), QPointF(0, 6)):
                painter.drawLine(pts[latest] - d, pts[latest] + d)
        if self.selected not in pts and labels and labels.keys().isdisjoint(pts):
            painter.setPen(QColor("#d0e6f1"))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "当前切片没有调用点，可点击查看搜索切片"
            )

    def _frame(self, p, base, vectors):
        x, y, z = vectors
        p.setPen(QPen(QColor("#28475d"), 1))
        for v, u, w in ((x, y, z), (y, x, z), (z, x, y)):
            for start in (base, base + u, base + w, base + u + w):
                p.drawLine(start, start + v)

    def _axis_key(self, p, vectors, side):
        mid = Qt.AlignmentFlag.AlignCenter
        origin = QPointF(61, 60)
        for i, (v, (name, values)) in enumerate(zip(vectors, self.ticks)):
            letter = "XYZ"[i]
            p.setPen(QPen(QColor("#79a8c2"), 1.5))
            p.drawLine(origin, origin + v * (34 / side))
            end = origin + v * (49 / side)
            p.setPen(QColor("#90e6fa"))
            p.drawText(QRectF(end.x() - 12, end.y() - 11, 24, 22), mid, letter)
            if self.height() < 260:
                x, y, width = self.width()-180, (i+.5)*self.height()/3-20, 180
            else:
                width = self.width() / 3
                x, y = i*width, self.height()-46
            p.drawText(QRectF(x, y, width, 20), mid, f"{letter} · {name}")
            p.setPen(QColor("#a8c5d8"))
            text = f"{values[0]:.8g}"
            if len(values) > 1:
                text += f" ~ {values[-1]:.8g}"
            p.drawText(QRectF(x, y+20, width, 20), mid, text)
