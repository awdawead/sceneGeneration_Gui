"""Small two-dimensional slice controls and canvas for scenario 4."""

from itertools import product

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QBrush
from PyQt6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)


class SliceCanvas(QWidget):
    picked = pyqtSignal(object)

    def __init__(self, search=False, parent=None):
        super().__init__(parent)
        self.search = search
        self.nodes = []
        self.labels = {}
        self.path = []
        self.origin = None
        self.latest_call = None
        self.boundary = None
        self.selected = None
        self.x_axis = 0
        self.y_axis = 1
        self.setMinimumHeight(240)
        self.setMouseTracking(True)

    def set_slice(self, nodes, x_axis, y_axis):
        self.nodes = list(nodes)
        self.x_axis, self.y_axis = x_axis, y_axis
        self.update()

    def set_data(self, labels, path=(), origin=None, latest_call=None, boundary=None):
        self.labels = dict(labels or {})
        self.path = list(path or [])
        self.origin = origin
        self.latest_call = latest_call
        self.boundary = boundary
        self.update()

    def _bounds(self):
        if not self.nodes:
            return 0, 1, 0, 1
        xs = [state[self.x_axis] for state in self.nodes]
        ys = [state[self.y_axis] for state in self.nodes]
        return min(xs), max(xs), min(ys), max(ys)

    def _map(self, state):
        left, top, right, bottom = 42, 28, 16, 30
        width = max(1, self.width() - left - right)
        height = max(1, self.height() - top - bottom)
        xmin, xmax, ymin, ymax = self._bounds()
        xr = (state[self.x_axis] - xmin) / max(1, xmax - xmin)
        yr = (state[self.y_axis] - ymin) / max(1, ymax - ymin)
        return QPointF(left + xr * width, top + (1 - yr) * height)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#061a2b"))
        left, top, right, bottom = 42, 28, 16, 30
        width = max(1, self.width() - left - right)
        height = max(1, self.height() - top - bottom)
        painter.setPen(QPen(QColor("#2b607d"), 1))
        painter.drawRect(QRectF(left, top, width, height))
        for state in self.nodes:
            point = self._map(state)
            label = self.labels.get(tuple(state))
            color = QColor("#ec4899") if label == 1 else QColor("#2563eb")
            if label is None:
                color = QColor("#64748b")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))
            painter.drawEllipse(point, 3.2, 3.2)
        if self.path:
            painter.setPen(QPen(QColor("#ffb55e"), 2))
            for first, second in zip(self.path, self.path[1:]):
                if first in self.nodes and second in self.nodes:
                    painter.drawLine(self._map(first), self._map(second))
        if self.selected in self.nodes:
            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(self._map(self.selected), 7, 7)
        painter.setPen(QColor("#a8c8db"))
        painter.drawText(8, 18, f"x{self.x_axis + 1}")
        painter.drawText(left + width - 28, self.height() - 8, f"x{self.y_axis + 1}")

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self.nodes:
            return
        state = min(self.nodes, key=lambda item: (self._map(item) - event.position()).manhattanLength())
        self.selected = tuple(state)
        self.picked.emit(self.selected)
        self.update()


class SliceView(QWidget):
    def __init__(self, search=False, parent=None):
        super().__init__(parent)
        self.flat = SliceCanvas(search=search, parent=self)
        self.canvas = self.flat
        self.search = search
        self.summary = QLabel("未选择切片")
        self.detail = QProgressBarCompat()
        self.locate = QPushButton("定位最新点")
        self.best = QPushButton("定位搜索路径")
        self.locate.setEnabled(False)
        self.best.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.summary)
        layout.addWidget(self.flat, 1)
        layout.addWidget(self.detail)
        actions = QHBoxLayout()
        actions.addWidget(self.locate)
        actions.addWidget(self.best)
        layout.addLayout(actions)

    def select_canvas(self, settings, nodes, ticks):
        self.flat.set_slice(nodes, *settings.dimensions)

    def render_slice(self, labels, path=(), origin=None, latest_call=None, boundary=None):
        self.flat.set_data(labels, path, origin, latest_call, boundary)


class QProgressBarCompat(QLabel):
    """A label-compatible progress display used by the compact slice panel."""

    def setRange(self, minimum, maximum):  # noqa: N802
        self.minimum, self.maximum = minimum, maximum

    def setValue(self, value):  # noqa: N802
        self.value = value

    def setFormat(self, text):  # noqa: N802
        self.setText(text)


class SliceSettings(QWidget):
    def __init__(self, variables, changed, parent=None):
        super().__init__(parent)
        self.variables = variables
        self.changed = changed
        self._axes = []
        self._fixed = []
        self.x = QComboBox()
        self.y = QComboBox()
        for index, variable in enumerate(variables):
            name = variable.get("source_column", variable.get("generic_name", f"x{index + 1}"))
            self.x.addItem(name, index)
            self.y.addItem(name, index)
        self.x.setCurrentIndex(min(2, self.x.count() - 1))
        self.y.setCurrentIndex(min(3, self.y.count() - 1))
        self.x.currentIndexChanged.connect(self._axis_changed)
        self.y.currentIndexChanged.connect(self._axis_changed)
        self.mode = QComboBox()
        self.mode.addItem("二维切片")
        self.size_input = QSpinBox()
        self.size_input.setRange(4, 100)
        self.size_input.setValue(22)
        self.alpha = QSpinBox()
        self.alpha.setRange(0, 100)
        self.alpha.setValue(75)
        self.locate = QPushButton("定位最新点")
        self.selectors = []
        self.defaults = []
        self.inputs = []
        layout = QHBoxLayout(self)
        layout.addWidget(QLabel("横轴"))
        layout.addWidget(self.x)
        layout.addWidget(QLabel("纵轴"))
        layout.addWidget(self.y)
        layout.addWidget(QLabel("显示"))
        layout.addWidget(self.mode)
        layout.addWidget(self.locate)
        layout.addStretch()

    @property
    def dimensions(self):
        return (self.x.currentData(), self.y.currentData())

    def _axis_changed(self):
        if self.x.currentData() == self.y.currentData() and self.y.count() > 1:
            replacement = self.x.currentData() - 1 if self.x.currentData() else 1
            self.y.blockSignals(True)
            self.y.setCurrentIndex(replacement)
            self.y.blockSignals(False)
        if self._axes:
            self.changed()

    def set_axes(self, axes):
        self._axes = [list(axis) for axis in axes]
        self._fixed = [axis[0] if axis else 0 for axis in self._axes]
        self._axis_changed()

    def show_state(self, state):
        if state is None:
            return
        self._fixed = list(state)
        if self._axes:
            self.changed()

    def slice(self):
        if not self._axes:
            return [], ((), ()), "未选择切片"
        x_axis, y_axis = self.dimensions
        selected = []
        for index, axis in enumerate(self._axes):
            selected.append(axis if index in (x_axis, y_axis) else [self._fixed[index]])
        nodes = [tuple(state) for state in product(*selected)]
        ticks = (tuple(self._axes[x_axis]), tuple(self._axes[y_axis]))
        fixed = "；".join(
            f"x{index + 1}={self._fixed[index]}"
            for index in range(len(self._fixed)) if index not in (x_axis, y_axis)
        )
        return nodes, ticks, fixed or "二维切片"
