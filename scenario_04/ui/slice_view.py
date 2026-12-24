"""Two synchronized views of a discrete five-dimensional grid."""
from itertools import product

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (QComboBox, QSpinBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
                             QLabel, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from ..domain import VARIABLE_NAMES
from .point_details import PickCanvas
from .visuals import panel_heading


def format_coordinate(value):
    """Show up to eight decimals without adding insignificant trailing zeros."""
    return f"{float(value):.8f}".rstrip("0").rstrip(".")


class SliceSettings(QFrame):
    def __init__(self, variables, refresh):
        super().__init__()
        self.setObjectName("card")
        self.variables = variables
        self.refresh = refresh
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 6)
        layout.setSpacing(3)
        heading = panel_heading("可视化设置")
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setToolTip("同步更新上方两张图，切换切片不改变试验参数")
        heading.addWidget(self.note)
        layout.addLayout(heading)
        row = QHBoxLayout()
        row.setSpacing(12)
        layout.addLayout(row, 1)
        axes = QGroupBox("显示维度")
        form = QGridLayout(axes)
        form.setContentsMargins(2, 0, 2, 0)
        form.setVerticalSpacing(3)
        form.setColumnStretch(1, 1)
        self.names = []
        for i, var in enumerate(variables):
            name, _, suffix = VARIABLE_NAMES[i].partition("(")
            unit = var.get("unit", suffix.rstrip(")"))
            self.names.append((var.get("display_name") or name) + (f"({unit})" if unit else ""))
        columns = [v["source_column"] for v in variables]
        preferred = [columns.index(k) for k in ("source_lon", "source_lat", "source_level_db") if k in columns]
        self.defaults = list(dict.fromkeys(preferred + list(range(len(columns)))))[:3]
        self.mode = QComboBox()
        self.mode.addItems(["二维切片", "三维切片"])
        form.addWidget(QLabel("可视化模式"), 0, 0)
        form.addWidget(self.mode, 0, 1)
        self.x, self.y, self.z = self.selectors = [QComboBox() for _ in range(3)]
        self.z_label = QLabel("Z 轴")
        for i, combo in enumerate(self.selectors):
            combo.addItems(self.names)
            combo.setCurrentIndex(self.defaults[i])
            combo.currentIndexChanged.connect(self._axis_changed)
            form.addWidget((QLabel("X 轴"), QLabel("Y 轴"), self.z_label)[i], i+1, 0)
            form.addWidget(combo, i+1, 1)
        self.mode.currentIndexChanged.connect(self._axis_changed)
        row.addWidget(axes, 1)
        self.fixed = QGroupBox("固定维度")
        self.form = QGridLayout(self.fixed)
        self.form.setContentsMargins(2, 0, 2, 0)
        self.form.setVerticalSpacing(3)
        self.form.setColumnStretch(1, 1)
        self.inputs = []
        for name in self.names:
            combo = QComboBox()
            combo.currentIndexChanged.connect(self.refresh)
            self.inputs.append((QLabel(name), combo))
        row.addWidget(self.fixed, 1)
        self.style_inputs = []
        self.size_input, self.alpha = QSpinBox(), QSpinBox()
        for title, box, high, default in [
            ("点大小", self.size_input, 100, 22), ("不透明度", self.alpha, 100, 75)
        ]:
            box.setRange(1, high)
            box.setValue(default)
            box.valueChanged.connect(refresh)
            self.style_inputs.append((QLabel(title), box))
        self.alpha.setSuffix("%")
        self.selection = self.defaults[:]

    def _axis_changed(self):
        sender = self.sender()
        if sender in self.selectors:
            index = self.selectors.index(sender)
            value = sender.currentIndex()
            if value in self.selection:
                other = self.selectors[self.selection.index(value)]
                other.blockSignals(True)
                other.setCurrentIndex(self.selection[index])
                other.blockSignals(False)
        self.selection = [c.currentIndex() for c in self.selectors]
        three = self.mode.currentIndex() == 1
        self.fixed.setTitle("固定维度与三维散点" if three else "固定维度")
        for widget in (self.z_label, self.z):
            widget.setVisible(three)
        self.dimensions = tuple(self.selection[:3 if three else 2])
        names = " × ".join(self.names[i].split("(")[0] for i in self.dimensions)
        self.note.setText(f"{names}    ·    同步更新两张图")
        while self.form.count():
            self.form.takeAt(0)
        row = 0
        for i, widgets in enumerate(self.inputs):
            for col, widget in enumerate(widgets):
                widget.setVisible(i not in self.dimensions)
                if i not in self.dimensions:
                    self.form.addWidget(widget, row, col)
            row += i not in self.dimensions
        for widgets in self.style_inputs:
            for col, widget in enumerate(widgets):
                widget.setVisible(three)
                if three:
                    self.form.addWidget(widget, row, col)
            row += 1
        self.refresh()

    def set_axes(self, axes):
        self.axes = axes
        for i, (_, combo) in enumerate(self.inputs):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for index in axes[i]:
                combo.addItem(f"{self.variables[i]['values'][index]:.10f}".rstrip("0").rstrip("."), index)
            combo.setCurrentIndex(axes[i].index(previous) if previous in axes[i] else (len(axes[i])-1)//2)
            combo.blockSignals(False)
        self._axis_changed()

    def show_state(self, state):
        for i, (_, combo) in enumerate(self.inputs):
            if i not in self.dimensions:
                combo.blockSignals(True)
                combo.setCurrentIndex(combo.findData(state[i]))
                combo.blockSignals(False)
        self.refresh()

    def slice(self):
        state = [combo.currentData() for _, combo in self.inputs]
        fixed = "     ·     ".join(f"{label.text()}  {combo.currentText()}" for i, (label, combo)
                                   in enumerate(self.inputs) if i not in self.dimensions)
        nodes = {}
        for pos in product(*(range(len(self.axes[i])) for i in self.dimensions)):
            for i, index in zip(self.dimensions, pos):
                state[i] = self.axes[i][index]
            nodes[tuple(state)] = pos
        ticks = [(self.names[i], [self.variables[i]["values"][j] for j in self.axes[i]])
                 for i in self.dimensions]
        return nodes, ticks, fixed


class SliceCanvas(PickCanvas):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(140)
        self.nodes = {}
        self.labels = {}
        self.path = []
        self.origin = None
        self.search = False

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.pick(event.position())

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#061a2b"))
        if not self.nodes:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        (xname, xs), (yname, ys) = self.ticks
        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        xlabels, ylabels = ([format_coordinate(v) for v in values] for values in (xs, ys))
        width = p.fontMetrics().horizontalAdvance
        half = max(42, max(map(width, xlabels)) // 2 + 4)
        compact = self.height() < 255
        left = max(88, max(map(width, ylabels)) + 12)
        top = 19 if compact else 38
        right = self.width()-half
        bottom = self.height() - (36 if compact else 54)
        def position(i, count, start, end):
            return start + (end-start) * (i/(count-1) if count > 1 else .5)
        xx = [position(i, len(xs), left, right) for i in range(len(xs))]
        yy = [position(i, len(ys), bottom, top) for i in range(len(ys))]
        center = Qt.AlignmentFlag.AlignCenter
        p.setPen(QColor("#90e6fa"))
        p.drawText(QRectF(6, 0 if compact else 4, 200, 20), Qt.AlignmentFlag.AlignLeft, yname)
        p.drawText(QRectF(left, self.height()-18 if compact else bottom+28, right-left, 18), center, xname)
        for i, x in enumerate(xx):
            p.setPen(QColor("#203e55"))
            p.drawLine(QPointF(x, top), QPointF(x, bottom))
            stride = max(1, int(2 * half * (len(xs)-1) / max(1, right-left)) + 1)
            if i == len(xs)-1 or (i % stride == 0 and len(xs)-1-i >= stride):
                p.setPen(QColor("#a8c5d8"))
                p.drawText(QRectF(x-half, bottom+(1 if compact else 6), 2*half, 18), center, xlabels[i])
        step = (bottom-top)/max(1, len(ys)-1)
        every = max(1, int(16 / max(step, 1)) + 1)
        for i, y in enumerate(yy):
            p.setPen(QColor("#203e55"))
            p.drawLine(QPointF(left, y), QPointF(right, y))
            if i != len(ys)-1 and (i % every or len(ys)-1-i < every):
                continue
            p.setPen(QColor("#a8c5d8"))
            p.drawText(QRectF(0, y-11, left-10, 22), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       ylabels[i])
        coords = {s: QPointF(xx[i], yy[j]) for s, (i, j) in self.nodes.items()}
        p.setPen(QPen(QColor("#48def7"), 2))
        for a, b in zip(self.path, self.path[1:]):
            if a in coords and b in coords:
                p.drawLine(coords[a], coords[b])
        p.setPen(Qt.PenStyle.NoPen)
        for s, point in coords.items():
            label = self.labels.get(s)
            p.setBrush(QColor("#36546a" if label is None else "#f25499" if label else "#347de0"))
            radius = 2 if label is None else min(5, max(3, step * .38))
            p.drawEllipse(point, radius, radius)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.path and self.path[-1] in coords:
            p.setPen(QPen(QColor("white"), 2))
            p.drawEllipse(coords[self.path[-1]], 8, 8)
        if self.origin in coords:
            p.setPen(QPen(QColor("#ffd166"), 2))
            p.drawEllipse(coords[self.origin], 11, 11)
        self.highlight(p, coords, min(16, max(6, step * .65)))
        if self.search and self.selected not in coords and self.labels and self.labels.keys().isdisjoint(coords):
            area = QRectF(left, top, right-left, bottom-top)
            p.setPen(QColor("#d0e6f1"))
            p.fillRect(QRectF(left, area.center().y()-28, area.width(), 56), QColor("#ed08283d"))
            p.drawText(area, center, "当前切片没有调用点\n可在右上角切换到智能体所在切片")


class SliceView(QFrame):
    def __init__(self, search=False):
        super().__init__()
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 5)
        layout.setSpacing(2)
        self.title = QLabel("搜索过程结果" if search else "二维真值切片")
        heading = panel_heading(self.title)
        if search:
            self.full_button = QPushButton("运行完整实验")
            self.full_button.setObjectName("primary")
            heading.addWidget(self.full_button)
        else:
            self.selection = QLabel()
            self.selection.setTextFormat(Qt.TextFormat.PlainText)
            self.selection.setStyleSheet("color:#6ae8f7")
            heading.addWidget(self.selection)
        self.reset_view = QPushButton("重置视角")
        self.reset_view.hide()
        heading.addWidget(self.reset_view)
        if search:
            self.best = QPushButton("查看搜索切片")
            self.best.setToolTip("保持显示轴，选择包含最多连续决策线段的切片。未移动时显示智能体起点。")
            heading.addWidget(self.best)
            self.locate = QPushButton("查看最近调用切片")
            self.locate.setToolTip("保持显示轴不变，将两图的固定维度切换到最近一次实际调用的取值")
            heading.addWidget(self.locate)
            for button in (self.full_button, self.best, self.locate, self.reset_view):
                button.setFixedHeight(30)
        layout.addLayout(heading)
        divider = QFrame()
        divider.setObjectName("processDivider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        self.selected = None
        self.volume = None
        self.canvas = self.flat = SliceCanvas()
        self.canvas.search = search
        layout.addWidget(self.canvas, 1)
        self.summary = QLabel()
        self.detail = QProgressBar() if search else QLabel()
        selected = '<font color="#b5fbff">○</font> 选中点'
        items = (
            ['<font color="#48def7">━</font> 搜索路径', '<font color="#ffd166">○</font> 填充起点',
             '<font color="#7997ab">●</font> 未调用', '◎ 智能体末点', selected]
            if search else
            ['<font color="#347de0">●</font> 失败场景', '<font color="#f25499">●</font> 成功场景',
             selected, '点击点位查看下方布放详情']
        )
        self.flat_legend = ("&nbsp;" * 6).join(items)
        self.legend = QLabel(self.flat_legend)
        self.legend.setToolTip("蓝点：失败（0） · 粉点：成功（1） · 灰点：未调用或无数据 · 坐标按节点等距排列")
        for widget in (self.summary, self.detail, self.legend):
            if isinstance(widget, QLabel):
                widget.setObjectName("progressText")
            widget.setFixedHeight(18)
            layout.addWidget(widget)

    def select_canvas(self, settings, nodes, ticks):
        three = len(ticks) == 3
        if not self.flat.search:
            self.title.setText("三维真值切片" if three else "二维真值切片")
        self.legend.setFixedHeight(32 if three else 18)
        if three and self.volume is None:
            from .plot_3d import VolumeCanvas
            self.volume = VolumeCanvas(self.flat.search)
            self.volume.picked.connect(self.flat.picked)
            self.layout().insertWidget(self.layout().indexOf(self.flat), self.volume, 1)
            self.reset_view.clicked.connect(self.volume.reset_view)
        self.flat.setVisible(not three)
        self.reset_view.setVisible(three)
        if self.volume is not None:
            self.volume.setVisible(three)
        self.canvas = self.volume if three else self.flat
        self.canvas.selected = self.selected
        if three:
            self.volume.configure(nodes, ticks, settings.size_input.value(), settings.alpha.value()/100)
        else:
            self.flat.nodes, self.flat.ticks = nodes, ticks
        self.legend.setText("蓝点 0 · 粉点 1 · 灰点未调用 · 青线移动 · 绿框起点 · 白环末点\n菱形 0/1 边界 · 金环填充起点 · 白十字当前填充点" if three and self.flat.search else self.flat_legend)

    def render_slice(self, labels, path=(), origin=None, latest=None, boundary=None):
        if self.canvas is self.flat:
            self.flat.labels, self.flat.path, self.flat.origin = labels, path, origin
            self.flat.update()
        else:
            self.volume.schedule(labels, path, origin, latest, boundary)

