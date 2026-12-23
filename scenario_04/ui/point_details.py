"""Read-only point inspection for scene 4."""

import json
from math import log10, atan2, cos, degrees, radians, sin

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QFrame,
    QTabBar,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..paths import ASSET_ROOT

CONFIG = ASSET_ROOT / "configs" / "situation_config.json"


def load_situation(path):
    def number(value, limit):
        if type(value) not in (int, float) or not -limit <= value <= limit:
            raise ValueError("经纬度超出范围或格式错误")
        return value

    latitude = None
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        latitude = number(cfg["waypoint_latitude"], 90)
        points = [
            (number(cfg[k]["lon"], 180), number(cfg[k]["lat"], 90))
            for k in ("searcher_initial", "target_initial")
        ]
        return latitude, points, ""
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return latitude, None, f"全局态势配置不可用，请检查 {path}：{exc}"


def local_xy(origin, point):
    lon, lat = origin
    east = radians((point[0] - lon + 180) % 360 - 180) * cos(radians(lat))
    return QPointF(east, radians(point[1] - lat)) * 6371000


def bearing(lat, lon, waypoint_lon, waypoint_lat):
    if lat == waypoint_lat and lon == waypoint_lon:
        return None
    a, b, delta = map(radians, (lat, waypoint_lat, waypoint_lon - lon))
    return degrees(atan2(sin(delta) * cos(b), cos(a) * sin(b) - sin(a) * cos(b) * cos(delta))) % 360


def fraction(value, values):
    low, high = min(values), max(values)
    return (value - low) / (high - low) if high != low else 0.5


class PickCanvas(QWidget):
    picked = pyqtSignal(tuple)
    selected = None

    def __init__(self):
        super().__init__()
        self.positions = {}

    def pick(self, pos, tolerance=10):
        if self.positions.keys() != self.nodes.keys():
            return
        nearest = None
        limit = tolerance**2
        for state, point in self.positions.items():
            delta = point - pos
            distance = QPointF.dotProduct(delta, delta)
            if distance <= limit and state in self.nodes:
                nearest, limit = state, distance
        if nearest is not None:
            self.picked.emit(nearest)

    def highlight(self, painter, positions):
        self.positions = positions
        if self.selected in positions:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#061a2b"), 4))
            painter.drawEllipse(positions[self.selected], 16, 16)
            painter.setPen(QPen(QColor("#b5fbff"), 2))
            painter.drawEllipse(positions[self.selected], 16, 16)


class Situation(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(175, 142)
        self.data = None
        self.global_mode = False
        self.points = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#061a2b"))
        if self.data is None:
            return
        angle, speed, level, label = self.data
        if self.global_mode:
            self.draw_global(p, angle, speed, level, label)
            return
        center = QPointF(self.width() / 2, self.height() / 2)
        span = min(center.x(), center.y()) - 10
        p.setPen(QPen(QColor("#28495e"), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0, center.y()), QPointF(self.width(), center.y()))
        p.drawLine(QPointF(center.x(), 0), QPointF(center.x(), self.height()))
        p.drawEllipse(center, span, span)
        p.setPen(QColor("#90e6fa"))
        p.drawText(8, 20, "↑ N")
        p.drawText(self.width() - 38, 20, "E →")
        if angle is not None:
            d = QPointF(sin(radians(angle)), -cos(radians(angle)))
            normal = QPointF(-d.y(), d.x())
            waypoint = center + d * span
            tip = center + d * span * (0.45 + 0.34 * speed)
            p.setPen(QPen(QColor("#55e4f5"), 2))
            p.drawLine(center, tip)
            p.setBrush(QColor("#55e4f5"))
            p.drawPolygon(QPolygonF([tip, tip - d * 7 + normal * 3, tip - d * 7 - normal * 3]))
        else:
            waypoint = center
        p.setPen(QPen(QColor("#ffd166"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(
            QPolygonF([waypoint + QPointF(x, y) for x, y in [(0, -6), (6, 0), (0, 6), (-6, 0)]])
        )
        self.draw_source(p, center, level, label)

    def draw_source(self, p, center, level, label):
        p.setBrush(QColor({None: "#8199a9", 0: "#347de0", 1: "#f25499"}[label]))
        p.setPen(QPen(QColor("#d4eeff"), 1))
        radius = 5 + 6 * level
        p.drawEllipse(center, radius, radius)

    def draw_global(self, p, angle, speed, level, label):
        xs, ys = zip(*[(q.x(), q.y()) for q in self.points])
        scale = (
            min(
                (self.width() - 24) / max(100, max(xs) - min(xs)),
                (self.height() - 38) / max(100, max(ys) - min(ys)),
            )
            / 1.26
        )
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        points = [
            QPointF(self.width() / 2 + (x - cx) * scale, self.height() / 2 - (y - cy) * scale)
            for x, y in zip(xs, ys)
        ]
        searcher, target, source, waypoint = points
        p.setPen(QPen(QColor("#28495e"), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0, searcher.y()), QPointF(self.width(), searcher.y()))
        p.drawLine(QPointF(searcher.x(), 0), QPointF(searcher.x(), self.height()))
        p.setPen(QColor("#90e6fa"))
        p.drawText(8, 16, "↑ N")
        p.drawText(self.width() - 38, 16, "E →")
        bar = 10 ** int(log10(90 / scale))
        p.drawLine(QPointF(10, self.height() - 7), QPointF(10 + bar * scale, self.height() - 7))
        p.drawText(10, self.height() - 11, f"{bar:g} m")
        if angle is not None:
            d = QPointF(sin(radians(angle)), -cos(radians(angle)))
            n = QPointF(-d.y(), d.x())
            tip = source + d * (20 + speed * 17)
            p.setPen(QPen(QColor("#55e4f5"), 2))
            p.setBrush(QColor("#55e4f5"))
            p.drawLine(source, tip)
            p.drawPolygon(QPolygonF([tip, tip - d * 7 + n * 3, tip - d * 7 - n * 3]))
        self.draw_source(p, source, level, label)
        diamond = [(0, -7), (7, 0), (0, 7), (-7, 0)]
        for pos, color, shape in [
            (searcher, "#48dfbc", [(0, -8), (-7, 6), (7, 6)]),
            (target, "#ffac58", diamond),
            (waypoint, "#ffd166", diamond),
        ]:
            p.setPen(QPen(QColor(color), 2))
            p.setBrush(Qt.BrushStyle.NoBrush if pos is waypoint else QColor(color))
            p.drawPolygon(QPolygonF([pos + QPointF(x, y) for x, y in shape]))
        occupied = [QRectF(q.x() - 10, q.y() - 10, 20, 20) for q in points]
        if angle is not None:
            occupied.append(QRectF(source, tip).normalized().adjusted(-4, -4, 4, 4))
        occupied.extend([QRectF(0, 0, 40, 18), QRectF(self.width() - 40, 0, 40, 18)])
        occupied.append(QRectF(0, self.height() - 30, 80, 30))
        for pos, name in zip(points, ("搜索体", "目标", "声源", "航路点")):
            width = p.fontMetrics().horizontalAdvance(name) + 6
            for dx, dy in [
                (-width / 2, -33),
                (-width / 2, 12),
                (12, -10),
                (-width - 12, -10),
                (-width / 2, -54),
                (-width / 2, 33),
            ]:
                box = QRectF(pos.x() + dx, pos.y() + dy, width, 20)
                if QRectF(self.rect()).contains(box) and not any(
                    box.intersects(b) for b in occupied
                ):
                    occupied.append(box)
                    p.setPen(QColor("#d4eeff"))
                    p.drawText(box, Qt.AlignmentFlag.AlignCenter, name)
                    break


class PointDetails(QFrame):
    def __init__(self, variables, parent):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.drag_offset = None
        self.setWindowTitle("场景4 · 初始态势")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.placed = False
        self.setObjectName("card")
        self.variables = variables
        self.state = None
        self.search = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        self.handle = QLabel("━━━━")
        self.handle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.handle.setFixedHeight(14)
        self.handle.setStyleSheet("color: #619eb2; background: transparent;")
        self.handle.setCursor(Qt.CursorShape.SizeAllCursor)
        self.handle.setToolTip("拖动移动窗口")
        layout.addWidget(self.handle)
        fields = QGroupBox("决策变量参数")
        grid = QGridLayout(fields)
        self.fields = []
        for i, name in enumerate(
            ("声源级", "声源速度", "声源经度", "声源纬度", "航路点经度", "航路点纬度",
             "初始航向")
        ):
            val = QLabel("—")
            val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(QLabel(name), i, 0)
            grid.addWidget(val, i, 1)
            self.fields.append(val)
        layout.addWidget(fields)
        self.latitude, self.fixed, error = load_situation(CONFIG)
        self.views = QTabBar()
        self.views.addTab("声源局部态势")
        self.views.addTab("全局任务态势")
        self.views.setTabEnabled(1, self.fixed is not None)
        layout.addWidget(self.views)
        if error:
            warning = QLabel("全局态势配置不可用，请检查 situation_config.json")
            warning.setToolTip(error)
            warning.setWordWrap(True)
            layout.addWidget(warning)
        group = QFrame()
        row = QVBoxLayout(group)
        self.plot = Situation()
        row.addWidget(self.plot, 1)
        legend = QLabel("航向角：以正北为0°顺时针计算\n"
                        "圆点大小表示声源级强度；箭头长度表示速度")
        legend.setAlignment(Qt.AlignmentFlag.AlignCenter)
        legend.setObjectName("muted")
        row.addWidget(legend)
        self.legend = legend
        self.local_text = legend.text()
        self.views.currentChanged.connect(self.switch_view)
        layout.addWidget(group, 1)
        hide = QPushButton("隐藏")
        hide.clicked.connect(self.hide)
        layout.addWidget(hide)
        self.resize(398, 548)

    def switch_view(self, index):
        self.plot.global_mode = index == 1
        self.legend.setText(
            "航向角：以正北为0°顺时针计算\n"
            "圆点大小表示声源级强度；箭头长度表示速度"
            if index
            else self.local_text
        )
        self.plot.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#092638"))
        painter.setPen(QPen(QColor("#267a91"), 1))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 10, 10)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag_offset = event.globalPosition().toPoint() - self.pos()
            event.accept()

    def mouseMoveEvent(self, event):
        if self.drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self.drag_offset)

    def mouseReleaseEvent(self, event):
        self.drag_offset = None

    def present(self):
        if not self.placed or not self.screen().availableGeometry().intersects(
            self.frameGeometry()
        ):
            window = self.parentWidget().window()
            bounds = window.frameGeometry().intersected(window.screen().availableGeometry())
            self.move(
                max(bounds.left(), bounds.right() - self.width() - 22),
                max(bounds.top(), bounds.center().y() - self.height() // 2),
            )
            self.placed = True
        self.show()
        self.raise_()

    def show_point(self, state, search, axes):
        self.state, self.search = state, search
        if state is None:
            self.hide()
            self.plot.data = None
            return
        values = {v["source_column"]: v["values"][i] for v, i in zip(self.variables, state)}

        def relative(key):
            index = next(i for i, v in enumerate(self.variables) if v["source_column"] == key)
            return fraction(values[key], [self.variables[index]["values"][j] for j in axes[index]])

        self.speed = relative("source_speed_knot")
        self.level = relative("source_level_db")
        self.angle = None
        if self.latitude is not None:
            self.angle = bearing(
                values["source_lat"], values["source_lon"], values["waypoint_lon"], self.latitude
            )
        if self.fixed:
            coords = self.fixed + [
                (values["source_lon"], values["source_lat"]),
                (values["waypoint_lon"], self.latitude),
            ]
            self.plot.points = [local_xy(self.fixed[0], q) for q in coords]
        texts = [
            f"{values['source_level_db']} dB",
            f"{values['source_speed_knot']} kn",
            f"{values['source_lon']}°",
            f"{values['source_lat']}°",
            f"{values['waypoint_lon']}°",
            f"{self.latitude}°（固定）" if self.latitude is not None else "配置不可用",
            (
                f"{round(self.angle,2)%360:.2f}°"
                if self.angle is not None
                else ("位置重合" if self.latitude is not None else "—")
            ),
        ]
        for field, text in zip(self.fields, texts):
            field.setText(text)

        self.plot.data = None

    def update_color(self, label):
        if self.latitude is None:
            self.plot.update()
            return
        data = self.angle, self.speed, self.level, label
        if self.plot.data != data:
            self.plot.data = data
            self.plot.update()
