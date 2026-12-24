"""Read-only point inspection for scene 4."""

import json
from math import atan2, cos, degrees, radians, sin

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..paths import ASSET_ROOT
from ..domain import VARIABLE_NAMES
from app.services.scenario_labels import entity_label, variable_label
from .task_area import TaskArea
from .visuals import panel_heading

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

    def highlight(self, painter, positions, radius=16):
        self.positions = positions
        if self.selected in positions:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#061a2b"), 4))
            painter.drawEllipse(positions[self.selected], radius, radius)
            painter.setPen(QPen(QColor("#b5fbff"), 2))
            painter.drawEllipse(positions[self.selected], radius, radius)


class Situation(QWidget):
    MARGIN = 9
    COLORS = {None: "#8199a9", 0: "#347de0", 1: "#f25499"}
    MARKERS = (
        (entity_label(4, "searcher", "搜索者"), "#48dfbc", [(0, -7), (-6, 5), (6, 5)]),
        ("目标点", "#ffac58", [(0, -6), (6, 0), (0, 6), (-6, 0)]),
        (entity_label(4, "waypoint", "航路点"), "#ffd166", [(0, -6), (6, 0), (0, 6), (-6, 0)]),
    )

    def __init__(self, area, fixed):
        super().__init__()
        self.setMinimumSize(150, 110)
        self.data = None
        self.area = area
        self.points = [*(fixed or []), None, None]
        if area is not None:
            area.changed.connect(self.update)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#061a2b"))
        if self.area is not None:
            self.draw_global(p)

    def draw_source(self, p, center, radius):
        p.setBrush(QColor(self.COLORS[self.data[-1] if self.data else None]))
        p.setPen(QPen(QColor("#d4eeff"), 1))
        p.drawEllipse(center, radius, radius)

    @staticmethod
    def draw_marker(p, pos, marker):
        name, ink, shape = marker
        p.setBrush(Qt.BrushStyle.NoBrush if name == "航路点" else QColor(ink))
        p.setPen(QPen(QColor(ink), 2))
        p.drawPolygon(QPolygonF([pos + QPointF(x, y) for x, y in shape]))

    def task_geometry(self):
        """Use a single metre scale on both axes, independent of the selected point."""
        west, east, south, north = self.area.bounds
        dx, dy = self.area.size_m
        padding = 2 * self.MARGIN
        scale = min((self.width()-padding) / dx, (self.height()-padding) / dy)
        width, height = dx * scale, dy * scale
        rect = QRectF((self.width()-width)/2, (self.height()-height)/2, width, height)

        def project(point):
            lon, lat = point
            return rect.topLeft() + QPointF((lon-west)/(east-west)*width, (north-lat)/(north-south)*height)

        return rect, scale, [project(point) if point is not None else None for point in self.points]

    def draw_global(self, p):
        rect, _, points = self.task_geometry()
        searcher, target, source, waypoint = points
        p.fillRect(rect, QColor("#092c40"))
        p.setPen(QPen(QColor("#20485c"), 1, Qt.PenStyle.DashLine))
        for i in range(1, 5):
            x = rect.left() + rect.width() * i / 5
            y = rect.top() + rect.height() * i / 5
            p.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            p.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        p.setPen(QPen(QColor("#388298"), 1))
        p.drawRect(rect)

        # Geographic north is up in this task-area projection.
        north_base = QPointF(rect.left() + 24, rect.top() + 38)
        north_tip = north_base + QPointF(0, -20)
        p.setPen(QPen(QColor("#8deaff"), 2))
        p.drawLine(north_base, north_tip)
        p.setBrush(QColor("#8deaff"))
        p.drawPolygon(QPolygonF([
            north_tip,
            north_tip + QPointF(-5, 8),
            north_tip + QPointF(5, 8),
        ]))
        p.setPen(QColor("#b9f2ff"))
        p.drawText(QRectF(north_base.x() + 8, north_tip.y() - 2, 30, 20), "北")

        if source is not None and self.data:
            angle, speed, level, _ = self.data
            if angle is not None:
                d = QPointF(sin(radians(angle)), -cos(radians(angle)))
                n = QPointF(-d.y(), d.x())
                tip = source + d * (16 + speed * 14)
                p.setPen(QPen(QColor("#55e4f5"), 1.5))
                p.setBrush(QColor("#55e4f5"))
                p.drawLine(source, tip)
                p.drawPolygon(QPolygonF([tip, tip - d*6 + n*3, tip - d*6 - n*3]))
            self.draw_source(p, source, 5 + 6 * level)
        for pos, marker in zip((searcher, target, waypoint), self.MARKERS):
            if pos is not None:
                self.draw_marker(p, pos, marker)


class SituationLegend(QWidget):
    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self.setFixedWidth(90)
        self.setMinimumHeight(88)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = p.font()
        font.setPixelSize(11)
        p.setFont(font)
        spacing = min(self.height() / 4, 26)
        for i, marker in enumerate((*self.plot.MARKERS, None)):
            icon = QPointF(7, self.height()/2 + (i-1.5)*spacing)
            p.save()
            p.translate(icon)
            p.scale(.75, .75)
            if marker is None:
                self.plot.draw_source(p, QPointF(), 6)
            else:
                self.plot.draw_marker(p, QPointF(), marker)
            p.restore()
            p.setPen(QColor("#d4eeff"))
            p.drawText(icon + QPointF(13, 4), marker[0] if marker else
                       f"{entity_label(4, 'decoy', '诱饵')}（{entity_label(4, 'source', '声源')}）")


class PointDetails(QFrame):
    """Show the selected point's placement and parameters together."""

    def __init__(self, variables, parent):
        super().__init__(parent)
        self.setObjectName("card")
        self.variables = variables
        self.state = None
        self.search = False
        self.latitude, self.fixed, error = load_situation(CONFIG)
        self.area = TaskArea(CONFIG, variables, self.fixed, self.latitude) if self.fixed else None
        self.fixed_waypoint = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 6)
        layout.setSpacing(3)
        heading = panel_heading("布放信息")
        self.hint = QLabel("点击上方点位查看布放信息")
        self.hint.setObjectName("muted")
        heading.addWidget(self.hint)
        self.area_button = QPushButton("区域设置")
        heading.addWidget(self.area_button)
        self.area_button.setEnabled(self.area is not None)
        if self.area is not None:
            self.area_button.clicked.connect(lambda: self.area.edit(self))
            self.area.changed.connect(self._update_area_warning)
        layout.addLayout(heading)

        row = QHBoxLayout()
        row.setSpacing(8)
        layout.addLayout(row, 1)
        self.plot = Situation(self.area, self.fixed)
        self.plot.setToolTip("航向角以正北为 0° 顺时针计算。圆点大小表示声源级强度，箭头长度表示速度。")
        self.legend = SituationLegend(self.plot)
        fields = QFrame()
        fields.setStyleSheet("QFrame#placementFields {background:#061a2b; border-radius:6px;}")
        fields.setObjectName("placementFields")
        grid = QGridLayout(fields)
        grid.setContentsMargins(8, 4, 8, 4)
        grid.setVerticalSpacing(0)
        grid.setHorizontalSpacing(6)
        grid.setColumnStretch(1, 1)
        self.fields = []
        names = [*VARIABLE_NAMES, variable_label(4, "waypoint_latitude", "航路点纬度"), "初始航向", "场景结果"]
        for i, name in enumerate(names):
            label = QLabel(name)
            label.setObjectName("muted")
            value = QLabel("—")
            value.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setObjectName("progressText")
            grid.addWidget(label, i, 0)
            grid.addWidget(value, i, 1)
            self.fields.append(value)
        fields.setMinimumWidth(220)
        row.addWidget(fields, 9)
        row.addWidget(self.plot, 12)
        row.addWidget(self.legend)
        self.warning = QLabel()
        layout.addWidget(self.warning)
        self._update_area_warning()
        if error:
            self.warning.setToolTip(error)

    def _update_area_warning(self):
        text = self.area.warning if self.area else "全局态势配置不可用，请检查 situation_config.json"
        self.warning.setText(text)
        self.warning.setVisible(bool(text))

    def set_fixed_waypoint(self, longitude):
        self.fixed_waypoint = (longitude, self.latitude) if longitude is not None else None
        if self.fixed and self.state is None:
            self.plot.points[3] = self.fixed_waypoint
            self.plot.update()

    def show_point(self, state, search, axes):
        self.state, self.search = state, search
        self.hint.setVisible(state is None)
        if state is None:
            for field in self.fields:
                field.setText("—")
            self.plot.data = None
            if self.fixed:
                self.plot.points[2:] = [None, self.fixed_waypoint]
            self.plot.update()
            self.legend.update()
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
            self.plot.points[2:] = [
                (values["source_lon"], values["source_lat"]),
                (values["waypoint_lon"], self.latitude),
            ]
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
        outcome = {0: "失败", 1: "成功", None: "未调用" if self.search else "无数据"}[label]
        self.fields[-1].setText(outcome)
        if self.latitude is None:
            self.plot.update()
            return
        data = self.angle, self.speed, self.level, label
        if self.plot.data != data:
            self.plot.data = data
            self.plot.update()
            self.legend.update()
