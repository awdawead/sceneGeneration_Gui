"""Scenario 4: five-dimensional parameters, run controls and evaluation records."""
import csv
from collections import Counter
import math
from pathlib import Path
import shutil
from tempfile import mkdtemp
from threading import Event
import time

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QObject, QSize, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QFrame, QGroupBox, QPushButton, QSizePolicy,
    QScrollArea, QSpinBox, QStackedWidget, QTableView,
    QVBoxLayout, QWidget,
)

from app.ui.widgets.experiment_log import ExperimentLog
from ..domain import DecisionDomainEnvironment, VARIABLE_NAMES, default_domain, select_axes
from ..paths import SCENARIO_ROOT, search_inputs
from .point_details import PointDetails
from .slice_view import SliceSettings, SliceView
from ..runner import ScenarioFourRunner
from ..seed_filling.inputs import read
from ..seed_filling.search import validate as validate_filling
from .visuals import StatusDecoration, tech_icon

SINGLE_TRIAL_STAGE = "单次试验"
LOG_PATH = SCENARIO_ROOT.parent / "logs" / "scene4_experiments.log"


def _read_config(path):
    try:
        data = read(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取配置文件 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}：JSON 顶层必须是对象")
    return data


def _algorithm_settings(runner, filling):
    search = _read_config(runner.search_config).get("search", {})
    if not isinstance(search, dict):
        raise ValueError(f"{runner.search_config}：search 必须是对象")
    settings = []
    for name, key, source, field, default, low, high in (
        ("随机种子", "random_seed", search, "seed", 42, 0, 999999),
        ("决策步数上限", "max_steps", search, "max_steps", 100, 0, 100000),
        ("填充迭代上限", "max_iterations", filling, "max_iterations", 1000, 1, 100000),
        ("连续无新增上限", "max_no_improvement", filling, "max_no_improvement", 20, 1, 100000),
    ):
        value = source.get(field, default)
        # QSpinBox would otherwise silently clamp out-of-range settings.
        if type(value) is not int or not low <= value <= high:
            location = (f"{runner.search_config}：search.{field}" if source is search
                        else f"{runner.filling_config}：{field}")
            raise ValueError(f"{location} 必须是 {low} 至 {high} 的整数，当前值为 {value!r}")
        settings.append((name, key, value, low, high))
    effective = {key: value for _, key, value, _, _ in settings if key != "max_steps"}
    try:
        validate_filling({**filling, **effective})
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{runner.filling_config}：填充配置缺失或无效：{exc}") from exc
    return settings


class FourTableModel(QAbstractTableModel):
    headers = ("序号", "阶段", "决策步/轮次", *VARIABLE_NAMES, "结果")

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
                  *event.get("physical_parameters", {}).values(), event.get("label", "—"))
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
            if kind == "seed_step" or len(pending) >= 32:
                self.stop.wait(max(0, 0.04 - (time.monotonic() - last)))
            if time.monotonic()-last >= 0.04 or kind in ("seed_complete", "fill_start", "seed_step"):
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
        self.fill_config = _read_config(self.runner.filling_config)
        self._initial_settings = _algorithm_settings(self.runner, self.fill_config)
        self.description = self.runner.describe()
        self.space = dict(dimension=self.description["dimension"], variables=self.description["variables"])
        self.node_count = math.prod(self.description["shape"])
        self.domain = default_domain(self.space)
        self.applied_axes = select_axes(self.space)
        self.thread = self.worker = None
        self.pause_event, self.stop_event = Event(), Event()
        self._run_limits = None
        self.result = self.boundary = None
        self.steps = self.rounds = self.queries = self.trial_count = 0
        self.filling_started = False
        self._positive_states = set()
        self._build()
        self._update_controls()
        self.log_page.append("场景4就绪，请配置运行参数。")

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
        table.horizontalHeader().setStretchLastSection(False)
        return table

    def _build(self):
        self.setObjectName("experimentPage")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        panels = QHBoxLayout()
        panels.setSpacing(10)
        self.truth_view = SliceView()
        self.search_view = SliceView(search=True)
        self.progress_bar = self.search_view.detail
        self.truth_view.setFixedHeight(430)
        self.search_view.setFixedHeight(430)
        panels.addWidget(self.truth_view, 1)
        panels.addWidget(self.search_view, 1)
        layout.addLayout(panels, 1)
        self.path = []
        self.searched = {}
        self.origin = None
        self.latest_call = None
        self.agent_calls = 0
        self.slice_settings = SliceSettings(self.space["variables"], self._refresh_slice)
        self.details = PointDetails(self.space["variables"], self)
        self.waypoint_index = next(i for i, v in enumerate(self.space["variables"])
                                   if v["source_column"] == "waypoint_lon")
        self.overview = QWidget()
        lower = QHBoxLayout(self.overview)
        lower.setContentsMargins(0, 0, 0, 0)
        lower.setSpacing(10)
        lower.addWidget(self.slice_settings, 1)
        lower.addWidget(self.details, 1)
        self.truth_view.flat.picked.connect(lambda state: self._pick_point(state, False))
        self.search_view.flat.picked.connect(lambda state: self._pick_point(state, True))
        self.search_view.locate.clicked.connect(self._locate_latest)
        self.search_view.best.clicked.connect(self._locate_path)
        paths = search_inputs(self.runner.search_config)
        env = DecisionDomainEnvironment(paths["decision_space"], paths["space_config"])
        self.truth = {s: env.get_label(s) for s in env.valid_states}
        # Source IDs need not follow grid order, especially after restricting the domain.
        indices = [f"i{i+1}" for i in range(env.dimension)]
        with Path(paths["decision_space"]).open(encoding="utf-8-sig", newline="") as stream:
            self.scenario_ids = {tuple(int(row[key]) for key in indices): row["scenario_id"]
                                 for row in csv.DictReader(stream) if row.get("scenario_id")}
        # The visualization remains visible while the experiment tabs scroll below it.
        self.overview.setFixedHeight(300)
        self.overview.setMaximumWidth(2460)
        layout.setAlignment(self.overview, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.overview, 34)
        self._build_tools(layout)
        self.search_view.full_button.clicked.connect(self.full_button.click)
        for key in ("max_steps", "max_iterations"):
            self.settings[key].valueChanged.connect(self._preview_limits)
        self._apply_slice_domain()
        self._update_metrics()

    def _apply_slice_domain(self):
        selected = list(map(set, self.applied_axes))
        labels = [label for state, label in self.truth.items()
                  if all(v in axis for v, axis in zip(state, selected))]
        self.total, self.successes = len(labels), sum(labels)
        self._set_limits()
        self.slice_settings.set_axes(self.applied_axes)

    def _preview_limits(self):
        self._set_limits()
        self._draw_search()

    def _set_limits(self, mode=None):
        # Adjacent neighborhoods share both endpoints. Include a final boundary check.
        degree = sum(min(2, len(axis)-1) for axis in self.applied_axes)
        steps = self.settings["max_steps"].value()
        extra = max(0, degree-1)
        agent = min(self.total, 1 + degree + (steps+1)*extra)
        cfg = self.fill_config
        per_round = cfg["local_candidates_per_iteration"] + cfg["global_samples_per_iteration"]
        rounds = self.settings["max_iterations"].value()
        cap = self.total if cfg["max_queries"] is None else min(self.total, cfg["max_queries"])
        fill = min(cap, 1 + per_round*(rounds-1))
        self.limit_info.setText(f"完整试验上限：智能体 {agent} + 填充 {fill} = {agent+fill} 次")
        self.limit_info.setToolTip(
            f"智能体：起点最多 {1+degree} 次，移动 {steps} 步和边界确认各最多新增 {extra} 次，最多 {self.total} 次。\n"
            f"下次完整试验填充上限：min({cap}, 1 + {per_round} × ({rounds} − 1))，第 1 轮仅调用初值。")
        if mode:
            if mode == "fill" and self._run_limits:
                agent = self._run_limits[0]
            self._run_limits = (agent, 0 if mode == "seed" else fill)
        self.agent_limit, self.fill_limit = self._run_limits or (agent, fill)
        self.progress_bar.setToolTip(
            f"智能体上限 {self.agent_limit} 次 + 本次计入的填充上限 {self.fill_limit} 次。\n"
            f"智能体按起点邻域、移动及边界确认计算。填充首轮 1 次，后续每轮最多 {per_round} 次，受额外预算限制。\n"
            "各阶段分别受有效节点数限制。一次决策或迭代可调用多次，提前结束时预算使用率可低于 100%。")

    def _locate_path(self):
        fixed = [i for i in range(5) if i not in self.slice_settings.dimensions]

        def key(state):
            return tuple(state[i] for i in fixed)

        segments = Counter(key(a) for a, b in zip(self.path, self.path[1:]) if key(a) == key(b))
        points = Counter(key(s) for s in self.searched)
        state = max(self.path or self.searched, key=lambda s: (segments[key(s)], points[key(s)]))
        self.slice_settings.show_state(state)
        self._show_plots()

    def _locate_latest(self):
        if self.latest_call is None:
            return
        self.slice_settings.show_state(self.latest_call)
        self._show_plots()

    def _show_plots(self):
        self.overview.show()

    def _pick_point(self, state, search):
        if state is not None:
            self.overview.show()
        scenario_id = self.scenario_ids.get(state)
        identifier = f"#{scenario_id}" if scenario_id else str(state)
        self.truth_view.selection.setText(f"已选中  ·  {identifier}" if state is not None else "")
        self.details.show_point(state, search, self.applied_axes)
        for view in (self.truth_view, self.search_view):
            view.selected = view.canvas.selected = state
            view.canvas.update()
        self._update_point()

    def _update_point(self):
        state = self.details.state
        if state is None:
            return
        labels = self.searched if self.details.search else self.truth
        self.details.update_color(labels.get(state))

    def _refresh_slice(self):
        nodes, ticks, fixed = self.slice_settings.slice()
        waypoint = self.waypoint_index
        longitude = None
        if waypoint not in self.slice_settings.dimensions:
            index = self.slice_settings.inputs[waypoint][1].currentData()
            longitude = self.space["variables"][waypoint]["values"][index]
        self.details.set_fixed_waypoint(longitude)
        if self.details.state is not None and self.details.state not in nodes:
            self._pick_point(None, False)
        for view in (self.truth_view, self.search_view):
            view.select_canvas(self.slice_settings, nodes, ticks)
        self.truth_view.render_slice(self.truth)
        labels = [self.truth[s] for s in nodes if s in self.truth]
        count = sum(labels)
        target = self.target_box.currentData()
        matches = count if target else len(labels)-count
        rate = f"{matches/len(labels):.2%}" if labels else "—"
        self.truth_view.summary.setText(fixed)
        metric = "成功率" if target else "失败率"
        self.truth_view.detail.setText(
            f"当前切片  {len(nodes)} 个点　　 失败  {len(labels)-count}　　 成功  {count}　　 {metric}  {rate}")
        self._draw_search()

    def _draw_search(self):
        self._update_point()
        canvas = self.search_view.canvas
        self.search_view.render_slice(self.searched, self.path, self.origin, self.latest_call, self.boundary)
        visible = sum(s in self.searched for s in canvas.nodes)
        calls = self.agent_calls + self.queries
        self.search_view.locate.setEnabled(self.latest_call is not None)
        self.search_view.best.setEnabled(bool(self.path or self.searched))
        self.search_view.summary.setText(
            f"智能体  {self.agent_calls} 次     ·     种子填充  {self.queries} 次     ·     "
            f"目标  {self.target_box.currentData()}     ·     当前切片  {visible} 个已评估点")
        if not self.busy and not self.filling_started:
            self._set_limits()
        limit = self.agent_limit + self.fill_limit
        self.progress_bar.setRange(0, max(1, limit))
        self.progress_bar.setValue(calls)
        ratio = f"{calls/limit:.2%}" if limit else "—"
        self.progress_bar.setFormat(f"累计实际调用 / 理论调用上限   {calls} / {limit} 次  ({ratio})")

    @staticmethod
    def _card():
        panel = QFrame()
        panel.setObjectName("card")
        row = QHBoxLayout(panel)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(14)
        return panel, row

    def _parameter_panel(self):
        configuration, row_layout = self._card()
        self.domain_group = QGroupBox("决策变量")
        row_layout.addWidget(self.domain_group, 3)
        grid = QGridLayout(self.domain_group)
        grid.setContentsMargins(2, 0, 2, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        for col, title in enumerate(("变量", "最小值", "最大值", "间隔")):
            grid.addWidget(QLabel(title), 0, col)
            if col:
                grid.setColumnStretch(col, 1)
        self.domain_inputs = []
        for row, (name, setting) in enumerate(zip(VARIABLE_NAMES, self.domain)):
            grid.addWidget(QLabel(name), row + 1, 0)
            widgets = {}
            for col, key in enumerate(("minimum", "maximum", "step"), 1):
                box = DomainSpinBox()
                box.setMinimumWidth(130)
                box.setDecimals(12)
                box.setRange(0 if key == "step" else -1e6, 1e6)
                if key == "step":
                    box.setSpecialValueText("非等间隔取值")
                box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                box.setValue(setting[key])
                box.setToolTip(f"{name} · {key}；仅选择已有网格节点")
                box.valueChanged.connect(self._domain_edited)
                grid.addWidget(box, row + 1, col)
                widgets[key] = box
            self.domain_inputs.append(widgets)
        self.apply_button = QPushButton("应用取值域")
        self.apply_button.setMinimumWidth(180)
        self.apply_button.clicked.connect(self.apply_domain)
        options = QGroupBox("算法参数与取值域")
        row_layout.addWidget(options, 2)
        right = QVBoxLayout(options)
        right.setContentsMargins(2, 0, 2, 0)
        self.domain_title = QLabel()
        self._show_domain_shape()
        right.addWidget(self.domain_title)
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        self.settings = {}
        for row, (name, key, value, low, high) in enumerate(self._initial_settings):
            box = QSpinBox()
            box.setRange(low, high)
            box.setValue(value)
            offset = (row % 2) * 2
            form.addWidget(QLabel(name), row // 2, offset)
            form.addWidget(box, row // 2, offset + 1)
            self.settings[key] = box
        right.addLayout(form)
        self.limit_info = QLabel()
        self.limit_info.setObjectName("muted")
        self.limit_info.setWordWrap(True)
        right.addWidget(self.limit_info)
        controls = QHBoxLayout()
        controls.addWidget(self.apply_button)
        controls.addSpacing(16)
        controls.addWidget(QLabel("关键场景目标"))
        self.target_box = QComboBox()
        self.target_box.addItem("结果 1（成功）", 1)
        self.target_box.addItem("结果 0（失败）", 0)
        self.default_target = self.fill_config["target_label"]
        self.target_box.setCurrentIndex(self.target_box.findData(self.default_target))
        self.target_box.setToolTip("切换目标会清空当前搜索结果，保留单次试验及已保存文件。")
        self.target_box.currentIndexChanged.connect(self._target_changed)
        controls.addWidget(self.target_box)
        controls.addStretch()
        right.addLayout(controls)
        return configuration

    def _target_changed(self):
        self._reset_results(keep_trials=True)
        self._refresh_slice()

    def _run_panel(self):
        panel, row_layout = self._card()
        trial, actions = QGroupBox("单次试验"), QGroupBox("优化试验")
        for group in (trial, actions):
            row_layout.addWidget(group, 1)
        column = QVBoxLayout(trial)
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
        column = QVBoxLayout(actions)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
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
        return panel

    def _status_panel(self):
        panel, row = self._card()
        self.metrics = {}
        self.metric_labels = {}
        panel.setToolTip("按已应用的五维取值域统计，不随显示切片变化。")
        for title, names in (
            ("真值", ("遍历性场景总次数", "成功场景次数", "成功率真值")),
            ("搜索结果", ("已发现成功场景次数", "成功率估计结果", "成功率估计误差")),
            ("试验效率", ("仿真试验调用次数", "遍历性试验总次数", "数字试验效率提升")),
            ("运行概况", ("状态", "数字试验运行次数", "已生成初值个数")),
        ):
            group = QGroupBox(title)
            group.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
            fields = QGridLayout(group)
            fields.setContentsMargins(2, 0, 2, 0)
            fields.setHorizontalSpacing(4)
            for i, name in enumerate(names):
                label, value = QLabel(name), QLabel("—")
                if name != "状态":
                    value.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
                label.setWordWrap(True)
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                fields.addWidget(label, i, 0)
                fields.addWidget(value, i, 1)
                fields.setRowStretch(i, 1)
                self.metrics[name] = value
                self.metric_labels[name] = label
            row.addWidget(group, 3)
        self.metrics["数字试验效率提升"].setToolTip("（总场景数 − 两阶段实际调用次数）÷ 总场景数")
        self.state_label = self.metrics["状态"]
        self.state_label.setWordWrap(True)
        self.state_label.setText("空闲")
        row.addWidget(StatusDecoration(), 1)
        return panel

    def _build_tools(self, layout):
        self.initial_model, self.query_model, self.positive_model = (FourTableModel(self) for _ in range(3))
        self.tables = [self._table(model) for model in (self.initial_model, self.query_model, self.positive_model)]
        self.log_page = ExperimentLog(LOG_PATH)
        self.logs = self.log_page.editor
        self.log_path_label = self.log_page.path_label
        self.reload_log_button = self.log_page.reload_button
        self.clear_log_button = self.log_page.clear_button
        self.data_pages = {"优化过程数据": self.tables[1], "已确认种子点": self.tables[0],
                           "关键场景集合": self.tables[2], "运行日志": self.log_page}

        self.lower_stack = QStackedWidget()
        self.lower_stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.tool_buttons = {}
        for page, title, icon in (
            (self._run_panel(), "运行控制", "play"),
            (self._status_panel(), "技术指标", "pulse"), (self._parameter_panel(), "参数配置", "settings"),
            (self.tables[1], "优化过程数据", "chart"), (self.tables[0], "已确认种子", "target"),
            (self.tables[2], "关键场景集合", "layers"), (self.log_page, "运行日志", "log"),
        ):
            self.lower_stack.addWidget(page)
            button = QPushButton(tech_icon(icon), title)
            button.setIconSize(QSize(16, 16))
            button.setMinimumHeight(32)
            button.setCheckable(True)
            button.setStyleSheet("QPushButton:checked {background:#087f98; border-color:#31d6e2; color:white;}")
            button.clicked.connect(lambda _, widget=page: self._select_tool(widget))
            self.tool_buttons[page] = button
            toolbar.addWidget(button, 1)
        layout.addLayout(toolbar)
        layout.addWidget(self.lower_stack, 42)
        self.data_pages = {"切片与布放": self.overview, "运行控制": self.lower_stack.widget(0),
                          "技术指标": self.lower_stack.widget(1), "参数配置": self.lower_stack.widget(2),
                          "优化过程数据": self.tables[1], "已确认种子点": self.tables[0],
                          "关键场景集合": self.tables[2], "运行日志": self.log_page}
        self.lower_stack.currentChanged.connect(self._sync_tools)
        self._sync_tools()

    def _select_tool(self, page):
        if page is self.lower_stack.currentWidget():
            self.tool_buttons[page].setChecked(True)
        else:
            self.lower_stack.setCurrentWidget(page)

    def _sync_tools(self):
        current = self.lower_stack.currentWidget()
        for page, button in self.tool_buttons.items():
            button.setChecked(page is current)
        # Only the visible panel should reserve space in the lower half.
        self.lower_stack.setMinimumHeight(current.minimumSizeHint().height())

    def domain_values(self):
        return [{key: widget.value() for key, widget in row.items()} for row in self.domain_inputs]

    def _show_domain_shape(self):
        shape = list(map(len, self.applied_axes))
        self.domain_title.setText(f"五维网格：{' × '.join(map(str, shape))} = {math.prod(shape):,} 个节点")

    def _domain_edited(self, *_):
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
            self.log_page.append(f"单次试验失败：{exc}")
            QMessageBox.warning(self, "单次试验失败", str(exc))
            return
        self.trial_result.setText(f"结果：{result['label']}")
        self._append_evaluations([dict(result, stage=SINGLE_TRIAL_STAGE)])
        self._update_metrics()
        self.tables[1].scrollToBottom()
        self.state_label.setText("单次试验完成")
        self.status_changed.emit("场景4 · 单次试验完成")
        params = "，".join(f"{name} {box.currentText()}" for name, box in zip(VARIABLE_NAMES, self.trial_inputs))
        outcome = "成功" if result["label"] else "失败"
        self.log_page.append(f"单次试验结果：{params}，结果 {result['label']}（{outcome}）")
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
            self._pick_point(None, False)
            self._apply_slice_domain()
            self._reset_results(keep_trials=False)
            self._sync_trial_inputs()
        self._show_domain_shape()
        self._update_controls()
        return True

    def _log_configuration(self, mode):
        name = {"full": "完整优化试验", "seed": "强化学习初值生成", "fill": "种子填充场景优化"}[mode]
        self.log_page.append(f"本轮配置：{name}，关键场景目标 {self.target_box.currentText()}，"
                             f"有效场景 {self.total} 个", section=True)
        ranges = []
        for title, axis in zip(VARIABLE_NAMES, self.domain):
            step = f"步长 {axis['step']:.12g}" if axis["step"] else "按原始网格"
            ranges.append(f"{title} {axis['minimum']:.12g}～{axis['maximum']:.12g}（{step}）")
        self.log_page.append("五维取值域：" + "，".join(ranges))
        parameters = [f"{title} {self.settings[key].value()}" for title, key, *_ in self._initial_settings]
        if mode != "seed":
            parameters.extend([f"每轮局部候选数 {self.fill_config['local_candidates_per_iteration']}",
                               f"每轮全局采样数 {self.fill_config['global_samples_per_iteration']}"])
        self.log_page.append("算法参数：" + "，".join(parameters))

    def start(self, mode="full"):
        if self.busy:
            return
        if not self._is_applied():
            QMessageBox.information(self, "参数尚未应用", "请先应用取值域，再运行试验。")
            return
        if mode == "fill" and not self._has_completed_seed_search():
            QMessageBox.information(self, "尚未完成初值搜索", "请先运行强化学习初值生成，或点击运行完整试验。")
            return
        if mode != "seed":
            try:
                filling = _read_config(self.runner.filling_config)
                validate_filling({**filling, **{key: self.settings[key].value()
                                               for key in ("max_iterations", "max_no_improvement", "random_seed")}})
            except (KeyError, ValueError) as exc:
                QMessageBox.warning(self, "填充配置无效", str(exc))
                return
            self.fill_config = filling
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
        self._show_plots()
        self._set_limits(mode)
        kwargs = dict(mode=mode, domain=self.domain, random_seed=values["random_seed"], max_steps=values["max_steps"],
                      filling_overrides={key: values[key] for key in ("max_iterations", "max_no_improvement")})
        kwargs["filling_overrides"]["target_label"] = self.target_box.currentData()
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
        self.state_label.setText("种子填充优化中" if mode == "fill" else "强化学习初值生成中")
        self._log_configuration(mode)
        if mode != "fill":
            self.log_page.append("开始强化学习初值生成")
        self._update_metrics()
        self._update_controls()
        self.busy_changed.emit()
        self.thread.start()

    def _progress(self, batch):
        records = []
        for kind, data in batch:
            if kind == "seed_step":
                self.steps = data["step"]
                self.path.append(tuple(data["state"]))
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
                self.log_page.append("开始种子填充优化")
                if not (self.pause_event.is_set() or self.stop_event.is_set()):
                    self.state_label.setText("种子填充优化中")
            elif kind == "fill_query":
                if data["source"] == "random_initial":
                    event = dict(data, stage="随机初值")
                    self.initial_model.replace([event])
                    self.log_page.append(f"强化学习未找到边界，使用随机初值（标签 {data['label']}）")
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
            if record["stage"] != SINGLE_TRIAL_STAGE:
                self.searched[node] = record["label"]
                if not record.get("cache_hit"):
                    self.latest_call = node
                if record["stage"] == "强化学习评价":
                    self.agent_calls += int(not record.get("cache_hit"))
                elif self.origin is None:
                    self.origin = node
            if record["label"] == self.target_box.currentData() and node not in self._positive_states:
                self._positive_states.add(node)
                positive.append(record)
        self.query_model.append(records)
        self.positive_model.append(positive)

    def _replace_evaluations(self, records):
        self.query_model.replace([])
        self.positive_model.replace([])
        self._positive_states.clear()
        self.searched.clear()
        self.latest_call = None
        self.agent_calls = 0
        self.origin = None
        self.trial_count = 0
        self._append_evaluations(records)

    def _update_metrics(self):
        total = self.total
        target = self.target_box.currentData()
        expected = self.successes if target else total - self.successes
        found = sum(label == target for label in self.searched.values())
        word = "成功" if target else "失败"
        for name, label in self.metric_labels.items():
            label.setText(name.replace("成功", word))
        self.metrics["成功率估计误差"].setToolTip(
            f"|{word}率真值 − {word}率估计结果| ÷ {word}率真值 × 100%，真值为零时显示 —")
        calls = self.agent_calls + self.queries
        values = {
            "遍历性场景总次数": total, "成功场景次数": expected,
            "成功率真值": f"{expected/total:.2%}" if total else "—",
            "已发现成功场景次数": found,
            "成功率估计结果": f"{found/total:.2%}" if total else "—",
            "成功率估计误差": f"{abs(expected - found) / expected:.2%}" if expected else "—",
            "仿真试验调用次数": calls, "遍历性试验总次数": total,
            "数字试验效率提升": f"{(total - calls) / total:.2%}" if total else "—",
            "数字试验运行次数": calls+self.trial_count, "已生成初值个数": self.initial_model.rowCount(),
        }
        for name, value in values.items():
            self.metrics[name].setText(str(value))
        self._draw_search()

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
        self.state_label.setText(text)
        unique = len(self.searched)
        successes = sum(self.searched.values())
        rate = f"{successes/unique:.2%}" if unique else "—"
        truth_rate = f"{self.successes/self.total:.2%}" if self.total else "—"
        self.log_page.append(
            f"本轮实验结果：{text}，决策 {self.steps} 步，填充 {self.rounds} 轮，"
            f"初值 {self.initial_model.rowCount()} 个，累计调用数字仿真次数 {self.agent_calls + self.queries} 次"
            f"（智能体 {self.agent_calls} 次，种子填充 {self.queries} 次）")
        self.log_page.append(
            f"去重后已评估 {unique} 个场景，失败场景 {unique-successes} 个，成功场景 {successes} 个，"
            f"已评估场景成功率 {rate}，真值成功率 {truth_rate}，耗时 {result['metadata']['elapsed_s']:.2f} 秒")
        if result["output_directory"]:
            try:
                self._save_result_images(Path(result["output_directory"]))
            except OSError as exc:
                self.log_page.append(f"结果图保存失败：{exc}")
            self.log_page.append(f"结果已保存：{result['output_directory']}")
        self.status_changed.emit(f"场景4 · {text}")

    def _failed(self, text):
        if self.boundary and not self.boundary.get("success"):
            self.boundary = None
        self.state_label.setText("运行失败")
        self.log_page.append(f"运行失败：{text}")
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
        for widget in (*self.settings.values(), self.target_box, self.domain_group, self.apply_button):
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
        self.search_view.full_button.setEnabled(self.full_button.isEnabled())

    def pause(self):
        if self.busy:
            self.pause_event.set()
            self.state_label.setText("暂停")
            self.log_page.append("暂停试验")
            self._update_controls()

    def resume(self):
        self.pause_event.clear()
        self.state_label.setText("运行中")
        self.log_page.append("继续试验")
        self._update_controls()

    def stop(self):
        if self.busy:
            self.stop_event.set()
            self.pause_event.clear()
            self.state_label.setText("正在停止…")
            self.log_page.append("正在停止试验")
            self._update_controls()

    def reset(self):
        if self.busy:
            return
        self._pick_point(None, False)
        self.domain = default_domain(self.space)
        self.applied_axes = select_axes(self.space)
        for widgets, defaults in zip(self.domain_inputs, self.domain):
            for key, box in widgets.items():
                box.setValue(defaults[key])
        self._applied_values = self.domain_values()
        for _, key, value, _, _ in self._initial_settings:
            self.settings[key].setValue(value)
        view = self.slice_settings
        for combo, index in [(self.target_box, self.target_box.findData(self.default_target)), (view.mode, 0), *zip(view.selectors, view.defaults),
                             (view.size_input, 22), (view.alpha, 75),
                             *((box, -1) for _, box in view.inputs)]:
            blocked = combo.blockSignals(True)
            if combo in (view.size_input, view.alpha):
                combo.setValue(index)
            else:
                combo.setCurrentIndex(index)
            combo.blockSignals(blocked)
        self._apply_slice_domain()
        self._show_domain_shape()
        self._sync_trial_inputs()
        for combo in self.trial_inputs:
            combo.setCurrentIndex(0)
        self._reset_results(keep_trials=False)
        self.log_page.append("场景4已重置，请配置运行参数。", section=True)

    def _reset_results(self, *, keep_trials):
        trials = [row for row in self.query_model.rows if row["stage"] == SINGLE_TRIAL_STAGE] if keep_trials else []
        self.result = self.boundary = None
        self._run_limits = None
        self.steps = self.rounds = self.queries = 0
        self.path.clear()
        self.filling_started = False
        self._replace_evaluations(trials)
        self.initial_model.replace([])
        if not keep_trials:
            self._clear_trial_result()
        self.state_label.setText("空闲")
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
                self._save_result_images(target)
                if trials:
                    columns = [variable["source_column"] for variable in self.space["variables"]]
                    with (target / "single_trials.csv").open("x", encoding="utf-8-sig", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=["label", *columns])
                        writer.writeheader()
                        for row in trials:
                            writer.writerow(dict(row["physical_parameters"], label=row["label"]))
                self.log_page.append(f"结果已导出：{target}")
            except (OSError, ValueError) as exc:
                self.log_page.append(f"导出失败：{exc}")
                QMessageBox.warning(self, "导出失败", str(exc))

    def _save_result_images(self, directory):
        """Save the two currently displayed scenario-4 result views."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name, view in (("scenario_04_truth_slice.png", self.truth_view),
                           ("scenario_04_search_slice.png", self.search_view)):
            image = view.canvas.grab()
            if image.isNull() or not image.save(str(directory / name)):
                raise OSError(f"无法保存结果图：{name}")
