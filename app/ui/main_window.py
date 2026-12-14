"""Five scenario entries with scenario 1's two-stage experiment controls."""

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox, QSizePolicy,
    QScrollArea, QStackedWidget, QStatusBar, QTabWidget, QTableView, QTextEdit, QVBoxLayout, QWidget,
)

from app.controllers.experiment_controller import ExperimentController
from app.core.enums import ObjectiveDirection, RunState
from app.services.export_service import export_results
from app.services.result_summary import APPLICATION_NAME, summarize, effective_initials, discovered_scenes
from app.core.decision_grid import axis_values, MAX_GRID_POINTS
from .widgets.result_model import ResultTableModel
from .widgets.process_view import ProcessView
from .widgets.visuals import HeaderBanner, PanelGroup, StatusDecoration, section_heading, tech_icon


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.controller = ExperimentController()
        self.scenario_four_page = None
        self._closing = False
        self._build_ui()
        self._connect()
        self._load_grid_inputs()
        self._refresh_snapshot(self.controller.snapshot)
        available = self.screen().availableGeometry()
        self.resize(min(1536, max(1180, available.width()-32)),
                    min(1024, max(700, available.height()-48)))
        self.setMinimumSize(1180, 700)
        self.setWindowTitle(APPLICATION_NAME)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("scenarioPage")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        banner = HeaderBanner()
        title_row = QHBoxLayout(banner)
        title_row.setContentsMargins(24, 10, 24, 10)
        title_row.setSpacing(16)
        title_mark = QLabel()
        title_mark.setPixmap(tech_icon("layers").pixmap(QSize(36, 36)))
        title_row.addWidget(title_mark)
        title = QLabel(APPLICATION_NAME)
        title.setObjectName("title")
        title_row.addWidget(title)
        title_row.addStretch()
        self.scene_badge = QLabel("场景1 · 强化学习与种子优化")
        self.scene_badge.setObjectName("sceneBadge")
        title_row.addWidget(self.scene_badge)
        layout.addWidget(banner)
        body = QHBoxLayout()
        body.setContentsMargins(16, 16, 16, 12)
        body.setSpacing(16)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(164)
        self.sidebar = sidebar
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 16, 16, 16)
        side.setSpacing(8)
        side.addWidget(section_heading("场景选择", "layers"))
        side.addSpacing(6)
        self.scene_buttons = {}
        for sid in self.controller.scenarios:
            button = QPushButton(f"场景{sid}")
            button.setObjectName("scene")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setChecked(sid == 1)
            button.clicked.connect(lambda checked, sid=sid: self._select_scene(sid))
            side.addWidget(button)
            self.scene_buttons[sid] = button
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setObjectName("navigationDivider")
        side.addSpacing(12)
        side.addWidget(divider)
        side.addSpacing(8)
        side.addWidget(section_heading("优化过程", "network"))
        side.addSpacing(6)
        self.page_buttons = {}
        for name in ("优化过程数据", "已确认种子点", "关键场景集合"):
            button = QPushButton(name)
            button.setObjectName("navigation")
            button.setCheckable(True)
            button.clicked.connect(lambda checked, name=name: self._show_data_page(name))
            side.addWidget(button)
            self.page_buttons[name] = button
        side.addStretch()
        body.addWidget(sidebar, 14)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(self._parameter_panel(), 44)
        top.addWidget(self._run_panel(), 32)
        top.addWidget(self._metrics_panel(), 24)
        content.addLayout(top, 42)
        plots = QHBoxLayout()
        plots.setSpacing(12)
        self.seed_view = ProcessView("强化学习初值生成过程", trajectory=True)
        self.filling_view = ProcessView("种子填充场景优化过程")
        self.seed_canvas, self.confirmed_canvas = self.seed_view.canvas, self.filling_view.canvas
        plots.addWidget(self.seed_view, 1)
        plots.addWidget(self.filling_view, 1)
        content.addLayout(plots, 40)
        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.table_model = ResultTableModel()
        self.seed_model = ResultTableModel(seed_mode=True)
        self.tabs.addTab(self._table(self.table_model), "优化过程数据")
        self.tabs.addTab(self._table(self.seed_model), "已确认种子")
        self.critical_model = ResultTableModel(critical_mode=True)
        self.tabs.addTab(self._table(self.critical_model), "关键场景集合")
        self.logs = QTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setPlainText("场景1就绪，请配置运行参数。")
        self.tabs.addTab(self.logs, "运行日志")
        for index, icon in enumerate(("chart", "target", "layers", "log")):
            self.tabs.setTabIcon(index, tech_icon(icon))
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.ensurePolished()
        self.tabs.setMinimumHeight(
            max(self.tabs.widget(i).minimumHeight() for i in range(3))
            + self.tabs.tabBar().sizeHint().height() + 8
        )
        self.data_pages = dict(zip(self.page_buttons, [self.tabs.widget(i) for i in range(3)]))
        self.tabs.currentChanged.connect(self._sync_navigation)
        self._sync_navigation()
        content.addWidget(self.tabs, 18)
        self.content_stack = QStackedWidget()
        experiment_page = QWidget()
        experiment_page.setObjectName("experimentPage")
        experiment_page.setLayout(content)
        self.content_scroll = QScrollArea()
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setWidget(experiment_page)
        self.content_stack.addWidget(self.content_scroll)
        pending_page = QWidget()
        pending_layout = QVBoxLayout(pending_page)
        pending_layout.addStretch()
        self.pending_label = QLabel("该场景待配置")
        self.pending_label.setObjectName("sectionTitle")
        self.pending_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pending_layout.addWidget(self.pending_label)
        pending_layout.addStretch()
        self.content_stack.addWidget(pending_page)
        body.addWidget(self.content_stack, 86)
        layout.addLayout(body, 1)
        for button in root.findChildren(QPushButton):
            button.setMinimumHeight(38 if button.objectName() in ("scene", "navigation") else 28)
        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())

    def _parameter_panel(self):
        box = PanelGroup("参数配置", "settings")
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        variables = QGroupBox("决策变量")
        grid = QGridLayout(variables)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        fields = [
            ("a 最小值", "a_min", 0), ("a 最大值", "a_max", 2700),
            ("b 最小值", "b_min", 2), ("b 最大值", "b_max", 5),
            ("a 间隔", "a_step", 20), ("b 间隔", "b_step", 0.1),
        ]
        self.grid_inputs = {}
        for i, (name, key, value) in enumerate(fields):
            display = QDoubleSpinBox()
            display.setRange(0.000001 if key.endswith("step") else -1000000, 1000000)
            display.setDecimals(2)
            display.setValue(value)
            display.setMinimumWidth(88)
            self.grid_inputs[key] = display
            grid.addWidget(QLabel(name), i // 2, i % 2 * 2)
            grid.addWidget(display, i // 2, i % 2 * 2 + 1)
        self.grid_info = QLabel()
        self.grid_info.setObjectName("muted")
        grid.addWidget(self.grid_info, 3, 0, 1, 4)
        self.apply_grid_button = QPushButton("应用")
        self.direction_combo = QComboBox()
        self.direction_combo.addItems([direction.value for direction in ObjectiveDirection])
        grid.addWidget(self.apply_grid_button, 4, 0, 1, 2)
        grid.addWidget(QLabel("寻优目标"), 4, 2)
        grid.addWidget(self.direction_combo, 4, 3)
        # source = QLabel("默认值来源：项目场景1测试配置。")
        # source.setObjectName("muted")
        # source.setWordWrap(True)
        # grid.addWidget(source, 5, 0, 1, 4)
        column.addWidget(variables)
        self.seed_spin = self._spin(42, 0, 999999)
        self.budget_spin = self._spin(200, 2, 4216)
        self.filling_iterations = self._spin(1000, 1, 10000)
        self.no_improvement_spin = self._spin(20, 1, 1000)
        algorithms = QHBoxLayout()
        algorithms.setSpacing(10)
        for title, fields in (
            ("初值生成算法参数", [("随机种子", self.seed_spin),
                                    ("实际查询预算", self.budget_spin)]),
            ("搜索子算法参数", [("填充迭代上限", self.filling_iterations),
                                ("连续无新增上限", self.no_improvement_spin)]),
        ):
            group = QGroupBox(title)
            form = QGridLayout(group)
            form.setContentsMargins(0, 0, 0, 0)
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(6)
            form.setColumnStretch(1, 1)
            for row, (label, widget) in enumerate(fields):
                form.addWidget(QLabel(label), row, 0)
                form.addWidget(widget, row, 1)
            algorithms.addWidget(group, 1)
        column.addLayout(algorithms)
        self.parameter_box = box
        return box

    def _run_panel(self):
        box = PanelGroup("运行控制", "play")
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        self.query_a = QDoubleSpinBox()
        self.query_a.setDecimals(2)
        self.query_a.setRange(0, 2700)
        self.query_a.setSingleStep(20)
        self.query_b = QDoubleSpinBox()
        self.query_b.setDecimals(2)
        self.query_b.setRange(2, 5)
        self.query_b.setSingleStep(0.1)
        grid.addWidget(QLabel("a 当前值"), 0, 0)
        grid.addWidget(self.query_a, 0, 1)
        grid.addWidget(QLabel("b 当前值"), 1, 0)
        grid.addWidget(self.query_b, 1, 1)
        self.query_button = QPushButton("运行单次试验")
        grid.addWidget(self.query_button, 2, 0, 1, 2)
        self.query_result = QLineEdit("—")
        self.query_result.setReadOnly(True)
        self.query_description = QLabel("等待查询")
        self.query_description.setWordWrap(True)
        grid.addWidget(QLabel("试验结果数值"), 3, 0)
        grid.addWidget(self.query_result, 3, 1)
        grid.addWidget(QLabel("试验结果说明"), 4, 0)
        grid.addWidget(self.query_description, 4, 1)
        self.full_run_button = QPushButton("运行完整试验")
        self.full_run_button.setObjectName("primary")
        grid.addWidget(self.full_run_button, 7, 0, 1, 2)
        self.start_button = QPushButton("强化学习初值生成")
        self.optimization_button = QPushButton("种子填充场景优化")
        self.optimization_button.setEnabled(False)
        grid.addWidget(self.start_button, 5, 0, 1, 2)
        grid.addWidget(self.optimization_button, 6, 0, 1, 2)
        self.pause_button = QPushButton("暂停")
        self.resume_button = QPushButton("继续")
        self.stop_button = QPushButton("停止")
        self.reset_button = QPushButton("重置")
        controls = QHBoxLayout()
        controls.setSpacing(6)
        for widget in (self.pause_button, self.resume_button, self.stop_button, self.reset_button):
            widget.setObjectName("runControl")
            widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            controls.addWidget(widget, 1)
        grid.addLayout(controls, 8, 0, 1, 2)
        self.export_button = QPushButton("导出试验结果")
        grid.addWidget(self.export_button, 9, 0, 1, 2)
        for button, icon in ((self.pause_button, "pause"), (self.resume_button, "play"),
                             (self.stop_button, "stop"), (self.reset_button, "reset"),
                             (self.export_button, "export")):
            button.setIcon(tech_icon(icon))
            button.setIconSize(QSize(14, 14))
        self.full_run_button.setMinimumHeight(32)
        self.run_box = box
        return box

    def _metrics_panel(self):
        box = PanelGroup("运行状态", "pulse")
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        self.metric_queries = QLabel()
        self.metric_seeds = QLabel()
        self.metric_critical = QLabel()
        self.metric_coverage = QLabel()
        self.metric_state = QLabel()
        for widget in (self.metric_queries, self.metric_seeds, self.metric_critical, self.metric_coverage, self.metric_state):
            widget.setWordWrap(True)
            widget.setProperty("metric", True)
            widget.setMinimumHeight(24)
            column.addWidget(widget)
        self.metric_coverage.setToolTip("实际评价调用次数 / 当前决策网格节点数；排除缓存命中，跨阶段复验和重复单次试验分别计数，比例可以超过100%。")
        column.addWidget(StatusDecoration(), 1)
        return box

    @staticmethod
    def _spin(value, minimum, maximum):
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(value)
        return widget

    @staticmethod
    def _panel(title, widget):
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        layout.addWidget(heading)
        layout.addWidget(widget, 1)
        return frame

    @staticmethod
    def _table(model):
        table = QTableView()
        table.setModel(model)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setDefaultSectionSize(30)
        table.horizontalHeader().setStretchLastSection(not model.seed_mode)
        if model.seed_mode:
            table.setColumnWidth(len(model.headers)-1, 80)
        table.ensurePolished()
        table.horizontalHeader().ensurePolished()
        table.setMinimumHeight(
            10 * table.verticalHeader().defaultSectionSize()
            + table.horizontalHeader().sizeHint().height()
            + table.horizontalScrollBar().sizeHint().height()
            + 2 * table.frameWidth() + 8
        )
        return table

    def _connect(self):
        self.query_button.clicked.connect(self._query)
        self.apply_grid_button.clicked.connect(self._apply_grid)
        for widget in self.grid_inputs.values():
            widget.valueChanged.connect(self._preview_grid)
        self.start_button.clicked.connect(lambda: self._start("seed"))
        self.full_run_button.clicked.connect(lambda: self._start("full"))
        self.optimization_button.clicked.connect(lambda: self._start("fill"))
        self.pause_button.clicked.connect(self.controller.pause)
        self.resume_button.clicked.connect(self.controller.resume)
        self.stop_button.clicked.connect(self.controller.stop)
        self.reset_button.clicked.connect(self.controller.reset)
        self.export_button.clicked.connect(self._export)
        self.controller.snapshot_changed.connect(self._refresh_snapshot)
        self.controller.state_changed.connect(self._refresh_snapshot)
        self.controller.log_message.connect(self._append_log)
        self.controller.log_message.connect(self.statusBar().showMessage)
        for widget in (self.seed_spin, self.budget_spin,
                       self.filling_iterations, self.no_improvement_spin):
            widget.valueChanged.connect(self._save_algorithm_inputs)
        self.direction_combo.currentTextChanged.connect(self._save_algorithm_inputs)

    def _append_log(self, message):
        self.controller.snapshot.logs.append(message)
        self.logs.append(message)

    def _show_data_page(self, name):
        if self.controller.current_id == 4 and self.scenario_four_page is not None:
            self.scenario_four_page.tabs.setCurrentIndex({"优化过程数据": 1, "已确认种子点": 0, "关键场景集合": 2}[name])
            self._sync_navigation()
            return
        if name in self.data_pages:
            self.tabs.setCurrentWidget(self.data_pages[name])
            self.content_scroll.ensureWidgetVisible(self.tabs)

    def _sync_navigation(self, *_):
        if self.controller.current_id == 4 and self.scenario_four_page is not None:
            selected = self.scenario_four_page.tabs.currentIndex()
            for name, button in self.page_buttons.items():
                button.setChecked({"优化过程数据": 1, "已确认种子点": 0, "关键场景集合": 2}[name] == selected)
            return
        current = self.tabs.currentWidget()
        for name, button in self.page_buttons.items():
            button.setChecked(self.data_pages[name] is current)

    def _query(self):
        if not self._require_applied_grid():
            return
        try:
            a, b = self.query_a.value(), self.query_b.value()
            self.controller.query_trial(a, b)
        except KeyError:
            self.query_result.setText("暂无试验结果")
            self.query_description.setText("当前网格点无可用评价结果")
            QMessageBox.warning(self, "无法评估", "该网格点没有对应的试验结果。固定测试数据保持不变。")
        except (ValueError, OSError) as exc:
            self.query_result.setText("无效网格点")
            self.query_description.setText("试验未执行")
            QMessageBox.warning(self, "试验未执行", "请使用当前决策网格中的有效参数。")

    def _grid_values(self):
        return {key: widget.value() for key, widget in self.grid_inputs.items()}

    def _preview_grid(self):
        grid = self._grid_values()
        try:
            a = axis_values(grid["a_min"], grid["a_max"], grid["a_step"])
            b = axis_values(grid["b_min"], grid["b_max"], grid["b_step"])
            total = len(a) * len(b)
            if total > MAX_GRID_POINTS:
                raise ValueError("网格过大，请增大间隔")
            self.grid_info.setText(f"决策网格：{len(a)} × {len(b)} = {total}个节点 · 二值评价")
        except ValueError as exc:
            self.grid_info.setText(str(exc))

    def _load_grid_inputs(self):
        for key, widget in self.grid_inputs.items():
            widget.setValue(getattr(self.controller.scenario.config, key))
        config = self.controller.config
        for widget, value in (
            (self.direction_combo, config.direction.value),
            (self.seed_spin, config.random_seed), (self.budget_spin, config.max_evaluations),
            (self.filling_iterations, config.filling_max_iterations),
            (self.no_improvement_spin, config.filling_max_no_improvement),
        ):
            widget.blockSignals(True)
            if isinstance(widget, QComboBox):
                widget.setCurrentText(value)
            else:
                widget.setValue(value)
            widget.blockSignals(False)
        self._preview_grid()
        self._sync_plot_bounds()

    def _sync_plot_bounds(self):
        config = self.controller.scenario.config
        grid = self.controller.scenario.decision_grid
        for plot in (self.seed_canvas, self.confirmed_canvas):
            plot.set_bounds(config.a_min, config.a_max, config.b_min, config.b_max)
            plot.set_grid(grid)
        self.query_a.setRange(config.a_min, config.a_max)
        self.query_a.setSingleStep(config.a_step)
        self.query_b.setRange(config.b_min, config.b_max)
        self.query_b.setSingleStep(config.b_step)
        size = len(grid.points)
        self.budget_spin.setMaximum(size)

    def _apply_grid(self):
        if self.controller.busy or self.controller.current_id != 1:
            return False
        try:
            self.controller.apply_grid(self._grid_values())
            self._sync_plot_bounds()
            return True
        except (ValueError, OSError):
            QMessageBox.warning(self, "网格参数无效", "请检查范围、间隔和网格大小；范围差值需能被间隔整除。")
            return False

    def _require_applied_grid(self):
        if self.controller.busy or self.controller.current_id != 1:
            return False
        if self._grid_values() != self.controller.scenario.decision_grid.parameters:
            QMessageBox.information(self, "参数尚未应用", "请先点击“应用”生成决策网格，再运行试验。")
            return False
        return True

    def _start(self, mode="seed"):
        if not self._require_applied_grid():
            return
        self._save_algorithm_inputs()
        try:
            self.controller.start(mode)
        except ValueError as exc:
            QMessageBox.warning(self, "无法启动试验", str(exc))

    def _save_algorithm_inputs(self, *_):
        config = self.controller.config
        config.direction = ObjectiveDirection(self.direction_combo.currentText())
        config.random_seed = self.seed_spin.value()
        config.max_evaluations = self.budget_spin.value()
        config.filling_max_iterations = self.filling_iterations.value()
        config.filling_max_no_improvement = self.no_improvement_spin.value()

    def _select_scene(self, sid):
        if self.scenario_four_page is not None and self.scenario_four_page.busy:
            return
        if self.controller.select_scenario(sid):
            if sid == 1:
                self._load_grid_inputs()
            self.logs.setPlainText("\n".join(self.controller.snapshot.logs))
            self._sync_navigation()

    def _refresh_snapshot(self, snapshot):
        sid = self.controller.current_id
        if sid == 4:
            if self.scenario_four_page is None:
                try:
                    from scenario_04.ui.scenario_04_page import ScenarioFourPage
                    self.scenario_four_page = ScenarioFourPage()
                except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
                    self.content_stack.setCurrentIndex(1)
                    self.pending_label.setText(f"场景4配置加载失败\n{exc}")
                    self.scene_badge.setText("场景4 · 配置错误")
                    self.statusBar().showMessage("场景4 · 请检查数据路径和转换报告")
                    for key, button in self.scene_buttons.items():
                        button.setChecked(key == 4)
                    return
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(self.scenario_four_page)
                self.content_stack.addWidget(scroll)
                self.scenario_four_scroll = scroll
                self.scenario_four_page.busy_changed.connect(lambda: self._refresh_snapshot(self.controller.snapshot))
                self.scenario_four_page.status_changed.connect(self.statusBar().showMessage)
                self.scenario_four_page.tabs.currentChanged.connect(self._sync_navigation)
            self.content_stack.setCurrentWidget(self.scenario_four_scroll)
            self.scene_badge.setText("场景4 · 五维强化学习与种子填充优化")
            busy = self.scenario_four_page.busy
            for key, button in self.scene_buttons.items():
                button.setChecked(key == 4)
                button.setEnabled(not busy)
            self._sync_navigation()
            self.statusBar().showMessage(f"场景4 · {self.scenario_four_page.state_label.text()}")
            if self._closing and not busy:
                QTimer.singleShot(0, self.close)
            return
        implemented = self.controller.scenario.config.implemented
        self.content_stack.setCurrentIndex(0 if implemented else 1)
        self.pending_label.setText(f"场景{sid} · 待配置\n后续在此接入该场景的模型与算法")
        self.scene_badge.setText(f"场景{sid} · xxx" if implemented else f"场景{sid} · 待配置")
        for key, button in self.scene_buttons.items():
            button.setChecked(key == sid)
            button.setEnabled(not self.controller.busy)
        self.statusBar().showMessage(f"场景{sid} · {snapshot.state.value}" if implemented else f"场景{sid} · 待配置")
        target_label = 1 if self.controller.config.direction == ObjectiveDirection.MAXIMIZE else 0
        filling_seed = (snapshot.filling_results[0] if snapshot.filling_results else
                        next((s for s in snapshot.seeds if s.confirmed and s.score == target_label), None))
        self.seed_view.set_history([], snapshot.seed_results, self.controller.busy)
        self.filling_view.set_history([filling_seed] if filling_seed else [], snapshot.filling_results, self.controller.busy)
        self.table_model.set_rows(snapshot.results)
        self.seed_model.set_rows(effective_initials(snapshot.seeds, self.controller.config.evaluation_mode), snapshot.results)
        self.critical_model.set_rows(discovered_scenes(snapshot.results))
        self.seed_view.set_progress("实际查询次数", sum(not p.cache_hit for p in snapshot.seed_results),
                                    self.controller.config.max_evaluations, "次（最大查询次数）")
        rounds = max((max(1, p.decision) for p in snapshot.filling_results), default=0)
        self.filling_view.set_progress("已执行填充轮数", rounds,
                                       self.controller.config.filling_max_iterations, "轮（最大填充轮数）")
        grid = getattr(self.controller.scenario, "decision_grid", None)
        stats = summarize(snapshot, len(grid.points) if grid else 0, self.controller.config.evaluation_mode)
        self.metric_queries.setText(f"数字试验运行次数：{stats.trial_count}")
        self.metric_critical.setText(f"已发现关键场景数：{stats.critical_count}")
        self.metric_coverage.setText(f"数字试验执行比例：{stats.ratio_text}")
        self.metric_seeds.setText(f"已生成初值个数：{stats.initial_count}")
        self.metric_state.setText(f"状态：{snapshot.state.value}")
        log_text = "\n".join(snapshot.logs)
        if self.logs.toPlainText() != log_text:
            self.logs.setPlainText(log_text)
        trial = next((p for p in reversed(snapshot.results) if p.stage == "single_trial"), None)
        from app.services.result_summary import trial_description
        self.query_result.setText(f"{trial.target_value:g}" if trial else "—")
        self.query_description.setText(trial_description(trial.target_value) if trial else "等待查询")
        self.query_description.setToolTip(self.query_description.text())
        busy = self.controller.busy
        self.full_run_button.setEnabled(implemented and not busy)
        self.start_button.setEnabled(implemented and not busy)
        self.optimization_button.setEnabled(self.controller.can_start_filling)
        self.reset_button.setEnabled(not busy)
        self.pause_button.setEnabled(busy and snapshot.state in (RunState.SEED_RUNNING, RunState.SEARCH_RUNNING))
        self.resume_button.setEnabled(busy and snapshot.state == RunState.PAUSED)
        self.stop_button.setEnabled(busy)
        self.export_button.setEnabled(not busy and bool(snapshot.results))
        for widget in (self.seed_spin, self.budget_spin, self.filling_iterations,
                       self.no_improvement_spin, self.direction_combo, self.apply_grid_button,
                       self.query_button, self.query_a, self.query_b, *self.grid_inputs.values()):
            widget.setEnabled(implemented and not busy)
        if self._closing and not busy:
            QTimer.singleShot(0, self.close)

    def _export(self):
        directory = QFileDialog.getExistingDirectory(self, "选择试验结果导出目录")
        if directory:
            from pathlib import Path
            from app.services.export_service import make_run_dir
            snapshot = self.controller.snapshot
            try:
                output = make_run_dir(self.controller.current_id, root=Path(directory))
                export_results(output, self.controller.config, snapshot.seeds, snapshot.results,
                               self.controller.scenario.config, snapshot.metadata)
                self.logs.append("试验结果已导出")
            except Exception as exc:
                QMessageBox.warning(self, "导出失败", "请检查输出目录权限或运行记录。")

    def closeEvent(self, event):
        if self.scenario_four_page is not None and self.scenario_four_page.busy:
            self._closing = True
            self.scenario_four_page.stop()
            event.ignore()
        elif self.controller.busy:
            self._closing = True
            self.controller.stop()
            event.ignore()
        else:
            event.accept()
