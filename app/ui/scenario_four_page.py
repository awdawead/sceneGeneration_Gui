"""Scenario 4: editable five-dimensional domain and a task-oriented workspace."""
import math
from pathlib import Path
import shutil
from threading import Event
import time

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QAbstractItemView, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea,
    QSpinBox, QTabWidget, QTableView, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from app.integrations.scenario_four.domain import VARIABLE_NAMES, default_domain, select_axes
from app.integrations.scenario_four.runner import ScenarioFourRunner
from .widgets.visuals import PanelGroup


class FourTableModel(QAbstractTableModel):
    headers = ("序号", "阶段", "决策步/轮次", *VARIABLE_NAMES, "结果", "缓存命中")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return None
        event = self.rows[index.row()]
        values = (index.row()+1, event.get("stage", ""), event.get("step", event.get("round", "—")),
                  *event.get("physical_parameters", {}).values(), event.get("label", "—"),
                  "是" if event.get("cache_hit") else "否")
        value = values[index.column()]
        return f"{value:.9f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)

    def replace(self, rows):
        self.beginResetModel()
        self.rows = list(rows)
        self.endResetModel()

    def append(self, rows):
        if rows:
            self.beginInsertRows(QModelIndex(), len(self.rows), len(self.rows)+len(rows)-1)
            self.rows.extend(rows)
            self.endInsertRows()


class DomainSpinBox(QDoubleSpinBox):
    def textFromValue(self, value):
        return f"{value:.12f}".rstrip("0").rstrip(".") or "0"


class FourWorker(QObject):
    progress = pyqtSignal(object)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, runner, kwargs, pause, stop):
        super().__init__()
        self.runner, self.kwargs, self.pause, self.stop = runner, kwargs, pause, stop

    @pyqtSlot()
    def run(self):
        pending = []
        last = time.monotonic()

        def checkpoint():
            while self.pause.is_set() and not self.stop.is_set():
                self.stop.wait(0.03)
            return not self.stop.is_set()

        def progress(kind, value):
            nonlocal last
            pending.append((kind, value))
            if time.monotonic()-last > 0.05 or kind in ("seed_complete", "fill_start"):
                self.progress.emit(pending[:])
                pending.clear()
                last = time.monotonic()

        try:
            result = self.runner.run(**self.kwargs, checkpoint=checkpoint, progress=progress)
            if pending:
                self.progress.emit(pending[:])
            self.completed.emit(result)
        except Exception as exc:
            if pending:
                self.progress.emit(pending[:])
            self.failed.emit(str(exc))


class ScenarioFourPage(QWidget):
    busy_changed = pyqtSignal()
    status_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.runner = ScenarioFourRunner()
        self.description = self.runner.describe()
        self.space = dict(dimension=5, variables=self.description["variables"])
        self.domain = default_domain(self.space)
        self.applied_axes = select_axes(self.space)
        self.thread = self.worker = None
        self.pause_event, self.stop_event = Event(), Event()
        self.result = self.boundary = None
        self.steps = self.rounds = self.queries = self.positive = 0
        self._build()
        self._update_controls()

    @property
    def busy(self):
        return self.thread is not None

    def _table(self, model):
        table = QTableView()
        table.setModel(model)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(32)
        table.horizontalHeader().setMinimumSectionSize(80)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.setMinimumHeight(32*10 + 65)
        return table

    def _build(self):
        self.setObjectName("experimentPage")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        configuration = PanelGroup("试验配置", "settings")
        configuration.setMinimumWidth(400)
        configuration.setMaximumWidth(510)
        left = QVBoxLayout(configuration)
        self.domain_title = QLabel("变量取值域 · 5维 · 30,240个节点")
        self.domain_title.setObjectName("sectionTitle")
        left.addWidget(self.domain_title)
        self.domain_table = QTableWidget(5, 4)
        self.domain_table.setHorizontalHeaderLabels(["变量", "最小值", "最大值", "间隔"])
        self.domain_table.verticalHeader().hide()
        self.domain_table.setMinimumHeight(238)
        self.domain_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.domain_inputs = []
        for row, (name, setting) in enumerate(zip(VARIABLE_NAMES, self.domain)):
            self.domain_table.setItem(row, 0, QTableWidgetItem(name))
            self.domain_table.item(row, 0).setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.domain_table.setRowHeight(row, 39)
            widgets = {}
            for col, key in enumerate(("minimum", "maximum", "step"), 1):
                box = DomainSpinBox()
                box.setStyleSheet("QDoubleSpinBox { font-size: 11px; padding: 3px 2px; }")
                box.setDecimals(12)
                box.setRange(0 if key == "step" else -1e6, 1e6)
                if key == "step":
                    box.setSpecialValueText("原始节点")
                box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                box.setValue(setting[key])
                box.setToolTip(f"{name} · {key}；仅选择已有网格节点")
                box.valueChanged.connect(self._domain_edited)
                self.domain_table.setCellWidget(row, col, box)
                widgets[key] = box
            self.domain_inputs.append(widgets)
        left.addWidget(self.domain_table)
        self.apply_button = QPushButton("应用取值域")
        self.apply_button.clicked.connect(self.apply_domain)
        left.addWidget(self.apply_button)
        self.domain_info = QLabel("当前网格：6 × 5 × 7 × 12 × 12 = 30,240个节点")
        self.domain_info.setWordWrap(True)
        self.domain_info.setObjectName("muted")
        left.addWidget(self.domain_info)
        note = QLabel("间隔为0时保留范围内原始节点。航路点经度含非等距末端；固定间隔须对应已有节点。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        left.addWidget(note)
        form = QGridLayout()
        self.settings = {}
        for row, (name, key, value, low, high) in enumerate((
            ("随机种子", "random_seed", 42, 0, 999999),
            ("强化学习决策步数上限", "max_steps", 100, 0, 100000),
            ("填充迭代上限", "max_iterations", 1000, 1, 100000),
            ("连续无新增上限", "max_no_improvement", 20, 1, 100000),
            ("填充评价上限（0为不限）", "max_queries", 0, 0, 30240),
        )):
            box = QSpinBox()
            box.setRange(low, high)
            box.setValue(value)
            form.addWidget(QLabel(name), row, 0)
            form.addWidget(box, row, 1)
            self.settings[key] = box
        left.addLayout(form)
        self.full_button = QPushButton("运行完整试验")
        self.full_button.setObjectName("primary")
        self.full_button.clicked.connect(lambda: self.start("full"))
        left.addWidget(self.full_button)
        actions = QHBoxLayout()
        self.seed_button, self.fill_button = QPushButton("初值生成"), QPushButton("种子填充优化")
        self.seed_button.clicked.connect(lambda: self.start("seed"))
        self.fill_button.clicked.connect(lambda: self.start("fill"))
        actions.addWidget(self.seed_button)
        actions.addWidget(self.fill_button)
        left.addLayout(actions)
        controls = QHBoxLayout()
        self.pause_button, self.resume_button = QPushButton("暂停"), QPushButton("继续")
        self.stop_button, self.reset_button = QPushButton("停止"), QPushButton("重置")
        for button in (self.pause_button, self.resume_button, self.stop_button, self.reset_button):
            controls.addWidget(button, 1)
        self.pause_button.clicked.connect(self.pause)
        self.resume_button.clicked.connect(self.resume)
        self.stop_button.clicked.connect(self.stop)
        self.reset_button.clicked.connect(self.reset)
        left.addLayout(controls)
        left.addStretch()
        layout.addWidget(configuration, 33)
        right = QVBoxLayout()
        self.stage_label = QLabel("① 参数确认    →    ② 初值生成    →    ③ 填充优化")
        self.stage_label.setObjectName("sectionTitle")
        right.addWidget(self.stage_label)
        initial_panel = PanelGroup("强化学习初值", "flask")
        initial = QVBoxLayout(initial_panel)
        self.initial_description = QLabel("来源：已训练智能体  ·  等待初值生成")
        initial.addWidget(self.initial_description)
        self.initial_values = QLabel("—")
        self.initial_values.setWordWrap(True)
        self.initial_values.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        initial.addWidget(self.initial_values)
        right.addWidget(initial_panel)
        stats_panel = PanelGroup("填充优化统计", "layers")
        stats = QVBoxLayout(stats_panel)
        self.metrics = QLabel()
        self.metrics.setProperty("metric", True)
        self.metrics.setWordWrap(True)
        stats.addWidget(self.metrics)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        stats.addWidget(self.progress_bar)
        self.state_label = QLabel("状态：空闲")
        stats.addWidget(self.state_label)
        right.addWidget(stats_panel)
        toolbar = QHBoxLayout()
        toolbar.addStretch()
        self.export_button = QPushButton("导出结果")
        self.export_button.clicked.connect(self.export_results)
        toolbar.addWidget(self.export_button)
        right.addLayout(toolbar)
        self.tabs = QTabWidget()
        self.initial_model, self.query_model, self.positive_model = (FourTableModel(self) for _ in range(3))
        self.tables = []
        for title, model in (("初值记录", self.initial_model), ("评价记录", self.query_model),
                             ("标签1结果", self.positive_model)):
            table = self._table(model)
            self.tables.append(table)
            self.tabs.addTab(table, title)
        self.logs = QTextEdit()
        self.logs.setReadOnly(True)
        self.tabs.addTab(self.logs, "运行日志")
        self.tabs.setCurrentIndex(1)
        right.addWidget(self.tabs, 1)
        layout.addLayout(right, 67)
        self._update_metrics()

    def domain_values(self):
        return [{key: widget.value() for key, widget in row.items()} for row in self.domain_inputs]

    def _domain_edited(self, *_):
        if hasattr(self, "domain_info"):
            self.domain_info.setText("取值域已编辑，请点击“应用取值域”")
            self._update_controls()

    def _is_applied(self):
        return self.domain_values() == self._applied_values

    def apply_domain(self):
        if self.busy:
            return False
        try:
            axes = select_axes(self.space, self.domain_values())
        except ValueError as exc:
            QMessageBox.warning(self, "取值域无效", str(exc))
            return False
        changed = axes != self.applied_axes
        self.domain, self.applied_axes = self.domain_values(), axes
        self._applied_values = self.domain_values()
        if changed:
            self.reset()
        shape = list(map(len, axes))
        self.domain_title.setText(f"变量取值域 · 5维 · {math.prod(shape):,}个节点")
        self.domain_info.setText(f"当前网格：{' × '.join(map(str, shape))} = {math.prod(shape):,}个节点")
        self._update_controls()
        return True

    def start(self, mode="full"):
        if self.busy:
            return
        if not self._is_applied():
            QMessageBox.information(self, "参数尚未应用", "请先应用取值域，再运行试验。")
            return
        if mode == "fill" and not (self.boundary and self.boundary.get("success")):
            QMessageBox.information(self, "缺少初值", "请先通过强化学习生成有效初值。")
            return
        if mode != "fill":
            self.reset()
        else:
            self.query_model.replace([r for r in self.query_model.rows if r["stage"] == "强化学习评价"])
            self.positive_model.replace([])
            self.queries = self.rounds = self.positive = 0
        self.result = None
        self.pause_event.clear()
        self.stop_event.clear()
        values = {key: box.value() for key, box in self.settings.items()}
        self.progress_bar.setRange(0, values["max_iterations"])
        kwargs = dict(mode=mode, domain=self.domain, random_seed=values["random_seed"], max_steps=values["max_steps"],
                      filling_overrides={key: (value or None) if key == "max_queries" else value
                                         for key, value in values.items()
                                         if key in ("max_iterations", "max_no_improvement", "max_queries")})
        if mode == "fill":
            kwargs["boundary_record"] = self.boundary
        self.thread = QThread(self)
        self.worker = FourWorker(self.runner, kwargs, self.pause_event, self.stop_event)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._progress)
        self.worker.completed.connect(self._completed)
        self.worker.failed.connect(self._failed)
        self.worker.completed.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.worker.completed.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._finished)
        self.state_label.setText("状态：运行中")
        self.logs.append("开始种子填充优化" if mode == "fill" else "开始强化学习初值生成")
        self._update_controls()
        self.busy_changed.emit()
        self.thread.start()

    def _progress(self, batch):
        records, positive = [], []
        for kind, data in batch:
            if kind == "seed_step":
                self.steps = data["step"]
                self.stage_label.setText(f"① 参数已确认    →    ② 初值生成：第{self.steps}步    →    ③ 填充优化")
            elif kind == "seed_query":
                records.append(dict(data, stage="强化学习评价", step=self.steps))
            elif kind == "seed_complete":
                self.boundary = data
                self.steps = data.get("steps", 0)
                if data.get("success"):
                    self.initial_description.setText(f"来源：已训练智能体  ·  已确认  ·  决策步数：{self.steps}")
                    physical = data["physical_parameters"]
                    self.initial_values.setText("\n".join(f"{name}：{value:.9f}" for name, value in zip(VARIABLE_NAMES, physical.values())))
                    self.initial_model.replace([dict(physical_parameters=physical, label=data["label"], stage="边界初值", step=self.steps)])
                else:
                    self.initial_description.setText("未找到有效初值；本轮不执行填充优化")
            elif kind == "fill_start":
                self.stage_label.setText("① 参数已确认    →    ② 初值已生成    →    ③ 填充优化中")
            elif kind == "fill_query":
                event = dict(data, stage="种子填充")
                records.append(event)
                self.queries, self.rounds = data["query"], data["round"]
                if data["label"] == 1:
                    positive.append(event)
                    self.positive += 1
        self.query_model.append(records)
        self.positive_model.append(positive)
        self._update_metrics()

    def _update_metrics(self):
        self.metrics.setText(f"强化学习决策步数：{self.steps}    填充评价次数：{self.queries}\n"
                             f"已发现标签1点：{self.positive}    已执行填充轮数：{self.rounds}")
        self.progress_bar.setValue(self.rounds)

    def _completed(self, result):
        self.result, self.boundary = result, result["boundary"]
        filling = result.get("filling") or {}
        reason = filling.get("termination_reason", self.boundary.get("termination_reason"))
        meanings = {"max_iterations": "达到填充轮数上限", "max_no_improvement": "连续无新增", "max_queries": "达到评价上限",
                    "all_cells_evaluated": "当前网格已全部评价", "dqn_no_boundary": "未找到边界初值", "stopped": "已停止",
                    "boundary_found": "初值已生成", "no_boundary": "未找到边界初值"}
        text = meanings.get(reason, reason or "已完成")
        self.state_label.setText(f"状态：{text}")
        self.stage_label.setText(f"① 参数已确认    →    ② 初值{'已生成' if self.boundary.get('success') else '未找到'}    →    ③ {text}")
        self.logs.append(text)
        self.logs.append(f"结果已保存：{result['output_directory']}")
        self.status_changed.emit(f"场景4 · {text}")

    def _failed(self, text):
        self.state_label.setText("状态：运行失败")
        self.logs.append(f"运行失败：{text}")
        self.status_changed.emit(f"场景4 · 运行失败：{text}")

    def _finished(self):
        thread = self.thread
        self.thread = self.worker = None
        thread.deleteLater()
        self._update_controls()
        self.busy_changed.emit()

    def _update_controls(self):
        if not hasattr(self, "_applied_values"):
            self._applied_values = self.domain_values()
        for widget in (*self.settings.values(), self.domain_table, self.apply_button):
            widget.setEnabled(not self.busy)
        for widget in (self.full_button, self.seed_button):
            widget.setEnabled(not self.busy and self._is_applied())
        self.fill_button.setEnabled(not self.busy and self._is_applied() and bool(self.boundary and self.boundary.get("success")))
        self.pause_button.setEnabled(self.busy and not self.pause_event.is_set() and not self.stop_event.is_set())
        self.resume_button.setEnabled(self.busy and self.pause_event.is_set() and not self.stop_event.is_set())
        self.stop_button.setEnabled(self.busy and not self.stop_event.is_set())
        self.reset_button.setEnabled(not self.busy)
        self.export_button.setEnabled(not self.busy and bool(self.result and self.result["output_directory"]))

    def pause(self):
        if self.busy:
            self.pause_event.set()
            self.state_label.setText("状态：暂停")
            self._update_controls()

    def resume(self):
        self.pause_event.clear()
        self.state_label.setText("状态：运行中")
        self._update_controls()

    def stop(self):
        if self.busy:
            self.stop_event.set()
            self.pause_event.clear()
            self.state_label.setText("状态：正在停止…")
            self._update_controls()

    def reset(self):
        if self.busy:
            return
        self.result = self.boundary = None
        self.steps = self.rounds = self.queries = self.positive = 0
        for model in (self.initial_model, self.query_model, self.positive_model):
            model.replace([])
        self.initial_description.setText("来源：已训练智能体  ·  等待初值生成")
        self.initial_values.setText("—")
        self.stage_label.setText("① 参数确认    →    ② 初值生成    →    ③ 填充优化")
        self.state_label.setText("状态：空闲")
        self.logs.clear()
        self._update_metrics()
        self._update_controls()

    def export_results(self):
        directory = QFileDialog.getExistingDirectory(self, "选择场景4结果导出目录")
        if directory and self.result and not self.busy:
            try:
                source = Path(self.result["output_directory"])
                target = Path(directory) / source.name
                if target.resolve().is_relative_to(source.resolve()):
                    raise ValueError("请另选导出目录，避免覆盖当前结果")
                shutil.copytree(source, target)
                self.logs.append(f"结果已导出：{target}")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "导出失败", str(exc))
