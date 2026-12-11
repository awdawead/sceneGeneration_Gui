"""Reusable live process panel with independent progress and recorded replay."""

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtWidgets import QFrame, QLabel, QPushButton, QProgressBar, QSlider, QHBoxLayout, QVBoxLayout

from .plot_canvas import PlotCanvas
from .visuals import tech_icon


class ProcessView(QFrame):
    def __init__(self, title, trajectory=False):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        mark = QLabel()
        mark.setPixmap(tech_icon("flask" if trajectory else "layers").pixmap(QSize(24, 24)))
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        title_row.addWidget(mark)
        title_row.addWidget(heading, 1)
        layout.addLayout(title_row)
        divider = QFrame()
        divider.setObjectName("processDivider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        self.progress_text = QLabel()
        self.progress_text.setObjectName("progressText")
        layout.addWidget(self.progress_text)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(20)
        layout.addWidget(self.progress)
        self.canvas = PlotCanvas("", kind="trajectory" if trajectory else "scatter")
        self.canvas.setMinimumHeight(280)
        layout.addWidget(self.canvas, 1)
        legend = ("蓝色实线：策略查询；橙色虚线：全局跳转；紫色点线：边界细化。\n"
                  "箭头与编号表示查询顺序；绿色方框为起点，白色菱形为当前末点。"
                  if trajectory else
                  "蓝色点：结果0；粉色点：结果1（关键场景）；粉色空心圈：本次填充初值。\n")
        # legend += "\n悬停查询点可查看访问明细。" if trajectory else ""
        self.legend = QLabel(legend)
        self.legend.setWordWrap(True)
        self.legend.setObjectName("muted")
        self.legend.setMinimumHeight(34)
        layout.addWidget(self.legend)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.play = QPushButton("回放")
        self.live = QPushButton("显示全部")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.position = QLabel("0 / 0")
        row.addWidget(self.play)
        row.addWidget(self.slider, 1)
        row.addWidget(self.position)
        row.addWidget(self.live)
        layout.addLayout(row)
        self.timer = QTimer(self)
        self.timer.setInterval(180)
        self.timer.timeout.connect(self._advance)
        self.play.clicked.connect(self._toggle)
        self.live.clicked.connect(self.show_all)
        self.slider.valueChanged.connect(self._render)
        self.points, self.seeds = [], []
        self._identity = ()

    def set_history(self, seeds, points, busy=False):
        identity = tuple(id(p) for p in points)
        changed = identity != self._identity
        self.points, self.seeds = list(points), list(seeds)
        self._identity = identity
        if changed or busy:
            self.timer.stop()
            self.play.setText("回放")
            self.slider.blockSignals(True)
            self.slider.setRange(0, len(points))
            self.slider.setValue(len(points))
            self.slider.blockSignals(False)
        self.play.setEnabled(bool(points) and not busy)
        self.slider.setEnabled(bool(points) and not busy)
        self.live.setEnabled(bool(points) and not busy)
        self._render(self.slider.value())

    def set_progress(self, name, value, maximum, unit):
        self.progress.setRange(0, maximum if maximum is not None else 0)
        if maximum is not None:
            self.progress.setValue(value)
        self.progress_text.setText(f"{name}：{value} / {maximum if maximum is not None else '未定义'} {unit}")

    def _render(self, end):
        # Confirmed initials become visible only on the complete frame.
        self.canvas.set_data(self.seeds if end == len(self.points) else [], self.points[:end])
        self.position.setText(f"{end} / {len(self.points)}")

    def _toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("继续回放")
        else:
            if self.slider.value() == len(self.points):
                self.slider.setValue(0)
            self.timer.start()
            self.play.setText("暂停回放")

    def _advance(self):
        self.slider.setValue(min(len(self.points), self.slider.value() + 1))
        if self.slider.value() == len(self.points):
            self.timer.stop()
            self.play.setText("重新回放")

    def show_all(self):
        self.timer.stop()
        self.play.setText("回放")
        self.slider.setValue(len(self.points))
