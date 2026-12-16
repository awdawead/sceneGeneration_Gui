"""Scenario 4: five-dimensional parameters, run controls and evaluation records."""
import csv
import math
from pathlib import Path
import shutil
from tempfile import mkdtemp
from threading import Event
import time

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QObject, QSize, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton, QSizePolicy,
    QSpinBox, QTabWidget, QTableView, QTableWidget, QTableWidgetItem, QTextEdit,
    QVBoxLayout, QWidget,
)

from ..domain import VARIABLE_NAMES, default_domain, select_axes
from ..runner import ScenarioFourRunner
from .visuals import PanelGroup, StatusDecoration, tech_icon

SINGLE_TRIAL_STAGE = "单次试验"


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
        self.space = dict(dimension=self.description["dimension"], variables=self.description["variables"])
        self.node_count = math.prod(self.description["shape"])
        self.domain = default_domain(self.space)
        self.applied_axes = select_axes(self.space)
        self.thread = self.worker = None
        self.pause_event, self.stop_event = Event(), Event()
        self.result = self.boundary = None
        self.steps = self.rounds = self.queries = self.trial_count = 0
        self.filling_started = False
        self._positive_states = set()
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
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self._parameter_panel(), 48)
        top.addWidget(self._run_panel(), 28)
        top.addWidget(self._status_panel(), 24)
        layout.addLayout(top)
        layout.addWidget(self._data_tabs(), 1)
        self._update_metrics()

    def _parameter_panel(self):
        configuration = PanelGroup("参数配置", "settings")
        configuration.setMinimumWidth(415)
        column = QVBoxLayout(configuration)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self.domain_title = QLabel(f"变量取值域 · 5维 · {self.node_count:,}个节点")
        self.domain_title.setProperty("metric", True)
        column.addWidget(self.domain_title)
        self.domain_table = QTableWidget(5, 4)
        self.domain_table.setHorizontalHeaderLabels(["变量", "最小值", "最大值", "间隔"])
        self.domain_table.verticalHeader().hide()
        self.domain_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.domain_inputs = []
        for row, (name, setting) in enumerate(zip(VARIABLE_NAMES, self.domain)):
            self.domain_table.setItem(row, 0, QTableWidgetItem(name))
            self.domain_table.item(row, 0).setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.domain_table.setRowHeight(row, 30)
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
        header_height = self.domain_table.horizontalHeader().sizeHint().height()
        rows_height = sum(self.domain_table.rowHeight(row) for row in range(self.domain_table.rowCount()))
        self.domain_table.setFixedHeight(header_height + rows_height + 2 * self.domain_table.frameWidth() + 4)
        column.addWidget(self.domain_table)
        domain_actions = QHBoxLayout()
        self.apply_button = QPushButton("应用取值域")
        self.apply_button.clicked.connect(self.apply_domain)
        domain_actions.addWidget(self.apply_button)
        shape = " × ".join(map(str, self.description["shape"]))
        self.domain_info = QLabel(f"当前网格：{shape} = {self.node_count:,}个节点")
        self.domain_info.setWordWrap(True)
        self.domain_info.setObjectName("muted")
        domain_actions.addWidget(self.domain_info, 1)
        column.addLayout(domain_actions)
        note = QLabel("间隔为0时使用原始节点；固定间隔须对应已有节点。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        column.addWidget(note)
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        self.settings = {}
        for row, (name, key, value, low, high) in enumerate((
            ("随机种子", "random_seed", 42, 0, 999999),
            ("决策步数上限", "max_steps", 100, 0, 100000),
            ("填充迭代上限", "max_iterations", 1000, 1, 100000),
            ("连续无新增上限", "max_no_improvement", 20, 1, 100000),
        )):
            box = QSpinBox()
            box.setRange(low, high)
            box.setValue(value)
            offset = (row % 2) * 2
            form.addWidget(QLabel(name), row // 2, offset)
            form.addWidget(box, row // 2, offset + 1)
            self.settings[key] = box
        column.addLayout(form)
        return configuration

    def _run_panel(self):
        panel = PanelGroup("运行控制", "play")
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        form = QGridLayout()
        form.setVerticalSpacing(4)
        form.setColumnStretch(1, 1)
        self.trial_inputs = []
        for row, name in enumerate(VARIABLE_NAMES):
            combo = QComboBox()
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.setAccessibleName(name)
            combo.currentIndexChanged.connect(self._clear_trial_result)
            form.addWidget(QLabel(name), row, 0)
            form.addWidget(combo, row, 1)
            self.trial_inputs.append(combo)
        column.addLayout(form)
        single = QHBoxLayout()
        self.trial_button = QPushButton("运行单次试验")
        self.trial_button.setMinimumHeight(28)
        self.trial_button.clicked.connect(self.run_single_trial)
        single.addWidget(self.trial_button, 1)
        self.trial_result = QLabel("结果：—")
        single.addWidget(self.trial_result)
        column.addLayout(single)
        self._sync_trial_inputs()
        self.seed_button = QPushButton("强化学习初值生成")
        self.fill_button = QPushButton("种子填充场景优化")
        self.seed_button.clicked.connect(lambda: self.start("seed"))
        self.fill_button.clicked.connect(lambda: self.start("fill"))
        self.full_button = QPushButton("运行完整试验")
        self.full_button.setObjectName("primary")
        self.full_button.clicked.connect(lambda: self.start("full"))
        for button in (self.seed_button, self.fill_button, self.full_button):
            button.setMinimumHeight(32)
            column.addWidget(button)
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.pause_button, self.resume_button = QPushButton("暂停"), QPushButton("继续")
        self.stop_button, self.reset_button = QPushButton("停止"), QPushButton("重置")
        for button, icon in ((self.pause_button, "pause"), (self.resume_button, "play"),
                             (self.stop_button, "stop"), (self.reset_button, "reset")):
            button.setObjectName("runControl")
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.setIcon(tech_icon(icon))
            button.setIconSize(QSize(14, 14))
            button.setMinimumHeight(28)
            controls.addWidget(button, 1)
        self.pause_button.clicked.connect(self.pause)
        self.resume_button.clicked.connect(self.resume)
        self.stop_button.clicked.connect(self.stop)
        self.reset_button.clicked.connect(self.reset)
        column.addLayout(controls)
        self.export_button = QPushButton("导出试验结果")
        self.export_button.setIcon(tech_icon("export"))
        self.export_button.setIconSize(QSize(14, 14))
        self.export_button.setMinimumHeight(32)
        self.export_button.clicked.connect(self.export_results)
        column.addWidget(self.export_button)
        column.addStretch()
        return panel

    def _status_panel(self):
        panel = PanelGroup("运行状态", "pulse")
        column = QVBoxLayout(panel)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        self.metric_steps = QLabel()
        self.metric_seeds = QLabel()
        self.metric_trials = QLabel()
        self.metric_queries = QLabel()
        self.metric_positive = QLabel()
        self.state_label = QLabel("状态：空闲")
        for label in (self.metric_steps, self.metric_seeds, self.metric_trials,
                      self.metric_queries, self.metric_positive, self.state_label):
            label.setProperty("metric", True)
            label.setWordWrap(True)
            column.addWidget(label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("填充轮次 %v / %m")
        column.addWidget(self.progress_bar)
        column.addWidget(StatusDecoration(), 1)
        return panel

    def _data_tabs(self):
        self.tabs = QTabWidget()
        self.initial_model, self.query_model, self.positive_model = (FourTableModel(self) for _ in range(3))
        self.tables = []
        for title, icon, model in (("已确认种子", "target", self.initial_model),
                                   ("优化过程数据", "chart", self.query_model),
                                   ("标签1结果集合", "layers", self.positive_model)):
            table = self._table(model)
            self.tables.append(table)
            self.tabs.addTab(table, tech_icon(icon), title)
        self.logs = QTextEdit()
        self.logs.setReadOnly(True)
        self.tabs.addTab(self.logs, tech_icon("log"), "运行日志")
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.setCurrentIndex(1)
        return self.tabs

    def domain_values(self):
        return [{key: widget.value() for key, widget in row.items()} for row in self.domain_inputs]

    def _domain_edited(self, *_):
        if hasattr(self, "domain_info"):
            self.domain_info.setText("取值域已编辑，请点击“应用取值域”")
            self._update_controls()

    def _is_applied(self):
        return self.domain_values() == self._applied_values

    def _has_completed_seed_search(self):
        return bool(self.boundary and self.boundary.get("termination_reason") != "stopped"
                    and (self.boundary.get("success") or self.boundary.get("termination_reason") == "no_boundary"))

    def _clear_trial_result(self, *_):
        self.trial_result.setText("结果：—")

    def _sync_trial_inputs(self):
        for combo, axis, variable in zip(self.trial_inputs, self.applied_axes, self.space["variables"]):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for index in axis:
                value = variable["values"][index]
                combo.addItem(f"{value:.12f}".rstrip("0").rstrip("."), index)
            combo.setCurrentIndex(max(0, combo.findData(previous)))
            combo.blockSignals(False)

    def run_single_trial(self):
        if self.busy or not self._is_applied():
            return
        state = tuple(combo.currentData() for combo in self.trial_inputs)
        try:
            result = self.runner.evaluate_point(state, domain=self.domain)
        except (OSError, KeyError, ValueError) as exc:
            self._clear_trial_result()
            QMessageBox.warning(self, "单次试验失败", str(exc))
            return
        self.trial_result.setText(f"结果：{result['label']}")
        self._append_evaluations([dict(result, stage=SINGLE_TRIAL_STAGE)])
        self._update_metrics()
        self.tabs.setCurrentWidget(self.tables[1])
        self.tables[1].scrollToBottom()
        self.state_label.setText("状态：单次试验完成")
        self.status_changed.emit("场景4 · 单次试验完成")
        self.logs.append(f"单次试验完成，评价结果：{result['label']}")
        self._update_controls()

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
            self._sync_trial_inputs()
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
        if mode == "fill" and not self._has_completed_seed_search():
            QMessageBox.information(self, "尚未完成初值搜索", "请先运行强化学习初值生成，或点击运行完整试验。")
            return
        if mode != "fill":
            self._reset_results(keep_trials=True)
        else:
            self._replace_evaluations([r for r in self.query_model.rows
                                       if r["stage"] in ("强化学习评价", SINGLE_TRIAL_STAGE)])
            self.queries = self.rounds = 0
            self.filling_started = False
        self.result = None
        self.pause_event.clear()
        self.stop_event.clear()
        values = {key: box.value() for key, box in self.settings.items()}
        self.progress_bar.setRange(0, values["max_iterations"])
        kwargs = dict(mode=mode, domain=self.domain, random_seed=values["random_seed"], max_steps=values["max_steps"],
                      filling_overrides={key: values[key] for key in ("max_iterations", "max_no_improvement")})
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
        self.state_label.setText("状态：种子填充优化中" if mode == "fill" else "状态：强化学习初值生成中")
        self.logs.append("开始种子填充优化" if mode == "fill" else "开始强化学习初值生成")
        self._update_metrics()
        self._update_controls()
        self.busy_changed.emit()
        self.thread.start()

    def _progress(self, batch):
        records = []
        for kind, data in batch:
            if kind == "seed_step":
                self.steps = data["step"]
            elif kind == "seed_query":
                records.append(dict(data, stage="强化学习评价", step=self.steps))
            elif kind == "seed_complete":
                self.boundary = data
                self.steps = data.get("steps", 0)
                self.initial_model.replace([])
                if data.get("success"):
                    physical = data["physical_parameters"]
                    self.initial_model.replace([dict(physical_parameters=physical, label=data["label"], stage="边界初值", step=self.steps)])
            elif kind == "fill_start":
                self.filling_started = True
                if not (self.pause_event.is_set() or self.stop_event.is_set()):
                    self.state_label.setText("状态：种子填充优化中")
            elif kind == "fill_query":
                if data["source"] == "random_initial":
                    event = dict(data, stage="随机初值")
                    self.initial_model.replace([event])
                    self.logs.append(f"强化学习未找到边界，使用随机初值（标签 {data['label']}）")
                else:
                    event = dict(data, stage="种子填充")
                records.append(event)
                self.queries, self.rounds = data["query"], data["round"]
        self._append_evaluations(records)
        self._update_metrics()

    def _append_evaluations(self, records):
        positive = []
        for record in records:
            if record["stage"] == SINGLE_TRIAL_STAGE:
                self.trial_count += 1
            node = tuple(record["state"])
            if record["label"] == 1 and node not in self._positive_states:
                self._positive_states.add(node)
                positive.append(record)
        self.query_model.append(records)
        self.positive_model.append(positive)

    def _replace_evaluations(self, records):
        self.query_model.replace([])
        self.positive_model.replace([])
        self._positive_states.clear()
        self.trial_count = 0
        self._append_evaluations(records)

    def _update_metrics(self):
        self.metric_steps.setText(f"强化学习决策步数：{self.steps}")
        self.metric_seeds.setText(f"已确认初值数：{self.initial_model.rowCount()}")
        self.metric_trials.setText(f"单次试验次数：{self.trial_count}")
        self.metric_queries.setText(f"填充评价次数：{self.queries}" if self.filling_started else "填充评价次数：未执行")
        self.metric_positive.setText(f"已发现标签1点：{len(self._positive_states)}")
        self.progress_bar.setValue(self.rounds)

    def _completed(self, result):
        self.result, self.boundary = result, result["boundary"]
        filling = result.get("filling") or {}
        if filling:
            self.filling_started = filling["status"] != "skipped"
            self.queries = filling["query_count"]
            self.rounds = filling["iterations"]
        self._update_metrics()
        reason = filling.get("termination_reason", self.boundary.get("termination_reason"))
        meanings = {"max_iterations": "达到填充轮数上限", "max_no_improvement": "连续无新增", "max_queries": "达到评价上限",
                    "all_cells_evaluated": "当前网格已全部评价", "stopped": "已停止",
                    "boundary_found": "初值已生成，可运行种子填充",
                    "no_boundary": "未找到边界，可用随机初值继续填充"}
        text = meanings.get(reason, reason or "已完成")
        if filling.get("seed_source") == "random_grid":
            text = f"随机初值填充 · {text}"
        self.state_label.setText(f"状态：{text}")
        self.logs.append(text)
        self.logs.append(f"结果已保存：{result['output_directory']}")
        self.status_changed.emit(f"场景4 · {text}")

    def _failed(self, text):
        if self.boundary and not self.boundary.get("success"):
            self.boundary = None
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
        for widget in (self.full_button, self.seed_button, self.trial_button, *self.trial_inputs):
            widget.setEnabled(not self.busy and self._is_applied())
        self.fill_button.setEnabled(not self.busy and self._is_applied() and self._has_completed_seed_search())
        self.pause_button.setEnabled(self.busy and not self.pause_event.is_set() and not self.stop_event.is_set())
        self.resume_button.setEnabled(self.busy and self.pause_event.is_set() and not self.stop_event.is_set())
        self.stop_button.setEnabled(self.busy and not self.stop_event.is_set())
        self.reset_button.setEnabled(not self.busy)
        has_trials = any(row["stage"] == SINGLE_TRIAL_STAGE for row in self.query_model.rows)
        has_run = bool(self.result and self.result["output_directory"])
        self.export_button.setEnabled(not self.busy and (has_run or has_trials))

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
        self._reset_results(keep_trials=False)

    def _reset_results(self, *, keep_trials):
        trials = [row for row in self.query_model.rows if row["stage"] == SINGLE_TRIAL_STAGE] if keep_trials else []
        self.result = self.boundary = None
        self.steps = self.rounds = self.queries = 0
        self.filling_started = False
        self._replace_evaluations(trials)
        self.initial_model.replace([])
        if not keep_trials:
            self._clear_trial_result()
        self.state_label.setText("状态：空闲")
        self.logs.clear()
        self._update_metrics()
        self._update_controls()

    def export_results(self):
        if self.busy:
            return
        directory = QFileDialog.getExistingDirectory(self, "选择场景4结果导出目录")
        if directory:
            try:
                trials = [row for row in self.query_model.rows if row["stage"] == SINGLE_TRIAL_STAGE]
                if self.result and self.result["output_directory"]:
                    source = Path(self.result["output_directory"])
                    target = Path(directory) / source.name
                    if target.resolve().is_relative_to(source.resolve()):
                        raise ValueError("请另选导出目录，避免覆盖当前结果")
                    shutil.copytree(source, target)
                elif trials:
                    target = Path(mkdtemp(prefix="single_trials_", dir=directory))
                else:
                    return
                if trials:
                    columns = [variable["source_column"] for variable in self.space["variables"]]
                    with (target / "single_trials.csv").open("x", encoding="utf-8-sig", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=["label", *columns])
                        writer.writeheader()
                        for row in trials:
                            writer.writerow(dict(row["physical_parameters"], label=row["label"]))
                self.logs.append(f"结果已导出：{target}")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "导出失败", str(exc))
