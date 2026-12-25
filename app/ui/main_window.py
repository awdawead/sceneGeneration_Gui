"""Five scenario entries with scenario 1's two-stage experiment controls."""

from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSpinBox, QSizePolicy,
    QScrollArea, QStackedWidget, QStatusBar, QTabWidget, QTableView, QVBoxLayout, QWidget,
    QHeaderView,
)

from app.controllers.experiment_controller import ExperimentController
from app.core.enums import ObjectiveDirection, RunState
from app.services.export_service import export_results
from app.services.result_summary import APPLICATION_NAME, summarize, effective_initials, discovered_scenes
from app.services.scenario_labels import scenario_name, scenario_title, variable_label
from app.core.decision_grid import axis_values, MAX_GRID_POINTS
from .widgets.experiment_log import ExperimentLog
from .widgets.result_model import ResultTableModel
from .widgets.process_view import ProcessView
from .widgets.visuals import HeaderBanner, StatusDecoration, section_heading, tech_icon


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.controller = ExperimentController()
        self._initial_grid = self.controller.scenario.decision_grid.parameters
        self._initial_config = replace(self.controller.config)
        self.speed_unit = self.controller.scenario.speed_unit
        self.scenario_two_page = None
        self.scenario_three_page = None
        self.scenario_four_page = None
        self._closing = False
        self._log_path = self._default_log_path()
        self._build_ui()
        self._connect()
        self._append_log("场景1就绪，请配置运行参数。")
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
        self.scene_badge = QLabel(f"{scenario_name(1)} · {scenario_title(1, '强化学习与种子优化')}")
        self.scene_badge.setObjectName("sceneBadge")
        title_row.addWidget(self.scene_badge)
        layout.addWidget(banner)
        body = QVBoxLayout()
        body.setContentsMargins(16, 10, 16, 12)
        body.setSpacing(8)
        navigation = QFrame()
        navigation.setObjectName("sidebar")
        nav_layout = QVBoxLayout(navigation)
        nav_layout.setContentsMargins(12, 8, 12, 8)
        nav_layout.setSpacing(5)
        scene_row = QHBoxLayout()
        scene_row.setSpacing(6)
        heading = section_heading("场景选择", "layers")
        heading.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        scene_row.addWidget(heading)
        scene_row.addSpacing(12)
        self.scene_buttons = {}
        for sid in self.controller.scenarios:
            button = QPushButton(f"场景{sid}")
            button.setObjectName("scene")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setChecked(sid == 1)
            button.setMinimumWidth(88)
            button.setMinimumHeight(42)
            button.clicked.connect(lambda checked, sid=sid: self._select_scene(sid))
            scene_row.addWidget(button)
            self.scene_buttons[sid] = button
        scene_row.addStretch(1)
        nav_layout.addLayout(scene_row)
        self.page_buttons = {}
        body.addWidget(navigation)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(12)
        self.parameter_box = self._parameter_panel()
        self.run_box = self._run_panel()
        self.metrics_box = self._metrics_panel()
        plots = QHBoxLayout()
        plots.setSpacing(12)
        self.truth_view = ProcessView("真值")
        self.search_view = ProcessView("测试场景优化搜索过程", trajectory=True)
        for view in (self.truth_view, self.search_view):
            view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        plots.addWidget(self.truth_view, 1)
        plots.addWidget(self.search_view, 1)
        self.search_view.full_button.clicked.connect(self.full_run_button.click)
        plots.setStretch(0, 1)
        plots.setStretch(1, 1)
        self.tabs = QTabWidget()
        self.tab_pages = {}
        for widget, title in ((self.run_box, "运行控制"), (self.metrics_box, "技术指标"), (self.parameter_box, "参数配置")):
            self.tab_pages[title] = widget
            self.tabs.addTab(widget, title)
        self.table_model = ResultTableModel(speed_unit=self.speed_unit)
        self.seed_model = ResultTableModel(seed_mode=True, speed_unit=self.speed_unit)
        self.tab_pages["优化过程数据"] = self._table(self.table_model)
        self.tabs.addTab(self.tab_pages["优化过程数据"], "优化过程数据")
        self.tab_pages["已确认种子点"] = self._table(self.seed_model)
        self.tabs.addTab(self.tab_pages["已确认种子点"], "已确认种子")
        self.critical_model = ResultTableModel(critical_mode=True, speed_unit=self.speed_unit)
        self.tab_pages["关键场景集合"] = self._table(self.critical_model)
        self.tabs.addTab(self.tab_pages["关键场景集合"], "关键场景集合")
        self.log_page = ExperimentLog(self._log_path)
        self.logs = self.log_page.editor
        self.log_path_label = self.log_page.path_label
        self.reload_log_button = self.log_page.reload_button
        self.clear_log_button = self.log_page.clear_button
        self.tab_pages["运行日志"] = self.log_page
        self.tabs.addTab(self.log_page, "运行日志")
        for index, icon in enumerate(("play", "pulse", "settings", "chart", "target", "layers", "log")):
            self.tabs.setTabIcon(index, tech_icon(icon))
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.ensurePolished()
        self.data_pages = {name: self.tab_pages[name] for name in self.page_buttons}
        self.tabs.currentChanged.connect(self._sync_navigation)
        self._sync_navigation()
        content.addLayout(plots, 1)
        content.addWidget(self.tabs)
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
        body.addWidget(self.content_stack, 1)
        layout.addLayout(body, 1)
        for button in root.findChildren(QPushButton):
            button.setMinimumHeight(42 if button.objectName() == "scene" else 28)
        self.setCentralWidget(root)
        self.tabs.setFixedHeight(
            max(panel.sizeHint().height() for panel in (self.run_box, self.metrics_box, self.parameter_box))
            + self.tabs.tabBar().sizeHint().height() + 8
        )
        self.setStatusBar(QStatusBar())

    def _parameter_panel(self):
        box = QFrame()
        box.setObjectName("card")
        column = QVBoxLayout(box)
        column.setContentsMargins(14, 6, 14, 6)
        column.setSpacing(4)
        parameter_row = QHBoxLayout()
        column.addLayout(parameter_row)
        parameter_row.setSpacing(16)
        time_name = variable_label(1, "a", "释放时间")
        speed_name = variable_label(1, "b", "速度")
        variables = QGroupBox(f"决策变量（{time_name}：s，{speed_name}：{self.speed_unit}）")
        grid = QGridLayout(variables)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        fields = [
            (f"{time_name}最小值", "a_min"), (f"{time_name}最大值", "a_max"),
            (f"{speed_name}最小值", "b_min"), (f"{speed_name}最大值", "b_max"),
            (f"{time_name}间隔", "a_step"), (f"{speed_name}间隔", "b_step"),
        ]
        self.grid_inputs = {}
        params = self.controller.scenario.decision_grid.parameters
        for i, (name, key) in enumerate(fields):
            display = QDoubleSpinBox()
            axis = [v for k, v in params.items() if k[0] == key[0]]
            precision = max(len(f"{v:.10f}".rstrip("0").split(".")[1]) for v in axis)
            display.setDecimals(max(2, precision))
            bound = max(1000000, *map(abs, axis))
            display.setRange(10 ** -display.decimals() if key.endswith("step") else -bound, bound)
            display.setValue(params[key])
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
        variables.setMaximumWidth(560)
        parameter_row.addWidget(variables, 2)
        algorithms = QWidget()
        algorithms.setMaximumWidth(560)
        groups = QVBoxLayout(algorithms)
        groups.setContentsMargins(0, 0, 0, 0)
        groups.setSpacing(4)
        parameter_row.addWidget(algorithms, 2)
        self.seed_spin = self._spin(42, 0, 999999)
        size = len(self.controller.scenario.decision_grid.points)
        self.budget_spin = self._spin(self.controller.config.max_evaluations, 2, size)
        self.filling_iterations = self._spin(1000, 1, 10000)
        self.no_improvement_spin = self._spin(20, 1, 1000)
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
            groups.addWidget(group, 1)
        parameter_row.addStretch(1)
        self.limit_info = QLabel()
        self.limit_info.setObjectName("muted")
        self.limit_info.setMinimumHeight(18)
        column.addWidget(self.limit_info)
        self.parameter_box = box
        return box

    def _run_panel(self):
        box = QFrame()
        box.setObjectName("card")
        layout = QHBoxLayout(box)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(16)
        time_name = variable_label(1, "a", "释放时间")
        speed_name = variable_label(1, "b", "速度")
        trial = QGroupBox(f"单次试验（{time_name}：s，{speed_name}：{self.speed_unit}）")
        optimization = QGroupBox("优化试验")
        grid = QGridLayout(trial)
        commands = QGridLayout(optimization)
        for group in (trial, optimization):
            group.setMaximumWidth(560)
            layout.addWidget(group, 2)
            group.layout().setContentsMargins(0, 0, 0, 0)
            group.layout().setVerticalSpacing(4)
            for row in range(5):
                group.layout().setRowStretch(row, 1)
                group.layout().setRowMinimumHeight(row, 30)
        layout.addStretch(1)
        self.query_a = QDoubleSpinBox()
        self.query_b = QDoubleSpinBox()
        for key, entry in (("a_min", self.query_a), ("b_min", self.query_b)):
            entry.setDecimals(self.grid_inputs[key].decimals())
            entry.setRange(self.grid_inputs[key].minimum(), self.grid_inputs[key].maximum())
            entry.setValue(self.grid_inputs[key].value())
        self.query_button = QPushButton("运行单次试验")
        grid.addWidget(self.query_button, 2, 0)
        self.query_result = QLineEdit("—")
        self.query_result.setReadOnly(True)
        self.query_description = QLabel("等待查询")
        self.query_description.setWordWrap(True)
        fields = [(0, QLabel(f"{time_name}当前值"), self.query_a), (1, QLabel(f"{speed_name}当前值"), self.query_b),
                  (3, QLabel("试验结果数值"), self.query_result), (4, QLabel("试验结果说明"), self.query_description)]
        label_width = max(label.sizeHint().width() for _, label, _ in fields)
        for row, label, field in fields:
            line = QHBoxLayout()
            line.setSpacing(8)
            label.setFixedWidth(label_width)
            line.addWidget(label)
            line.addWidget(field, 1)
            grid.addLayout(line, row, 0, Qt.AlignmentFlag.AlignVCenter)
        self.full_run_button = QPushButton("运行完整试验")
        self.full_run_button.setObjectName("primary")
        self.start_button = QPushButton("强化学习初值生成")
        self.optimization_button = QPushButton("种子填充场景优化")
        self.optimization_button.setEnabled(False)
        commands.addWidget(self.start_button, 0, 0)
        commands.addWidget(self.optimization_button, 1, 0)
        commands.addWidget(self.full_run_button, 2, 0)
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
        commands.addLayout(controls, 3, 0)
        self.export_button = QPushButton("导出试验结果")
        commands.addWidget(self.export_button, 4, 0)
        for button, icon in ((self.pause_button, "pause"), (self.resume_button, "play"),
                             (self.stop_button, "stop"), (self.reset_button, "reset"),
                             (self.export_button, "export")):
            button.setIcon(tech_icon(icon))
            button.setIconSize(QSize(14, 14))
        self.full_run_button.setMinimumHeight(32)
        self.run_box = box
        return box

    def _metrics_panel(self):
        box = QFrame()
        box.setObjectName("card")
        row = QHBoxLayout(box)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(12)
        self.status_values = {}
        for title, names in (
            ("真值", ("总场景个数", "成功场景个数", "成功率")),
            ("搜索结果", ("已发现成功场景个数", "成功率估计结果", "成功率估计误差")),
            ("试验效率", ("累计调用数字仿真次数", "遍历性场景总个数", "数字试验效率提升")),
            ("运行概况", ("状态", "数字试验运行次数", "已生成初值个数")),
        ):
            group = QGroupBox(title)
            group.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
            fields = QGridLayout(group)
            fields.setContentsMargins(2, 0, 2, 0)
            fields.setHorizontalSpacing(4)
            fields.setColumnStretch(1, 1)
            for i, name in enumerate(names):
                value = QLabel("—")
                label = QLabel(name)
                label.setWordWrap(True)
                value.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                fields.setRowStretch(i, 1)
                fields.addWidget(label, i, 0)
                fields.addWidget(value, i, 1)
                self.status_values[name] = value
            row.addWidget(group, 3)
        self.status_values["已发现成功场景个数"].setToolTip("两阶段结果为 1 的网格点，按坐标去重，不含单次试验。")
        self.status_values["累计调用数字仿真次数"].setToolTip("两阶段实际调用，含初值复验，不含缓存命中和单次试验。")
        self.status_values["数字试验效率提升"].setToolTip("（总场景个数 − 累计调用数字仿真次数）÷ 总场景个数")
        self.status_values["成功率估计误差"].setToolTip("|真值成功率 − 估计成功率| ÷ 真值成功率 × 100%，真值为零时显示 —")
        row.addWidget(StatusDecoration(), 1)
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
        table.setTextElideMode(Qt.TextElideMode.ElideNone)
        table.verticalHeader().setDefaultSectionSize(30)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(False)
        if model.seed_mode:
            table.setColumnWidth(len(model.headers)-1, 80)
        table.ensurePolished()
        table.horizontalHeader().ensurePolished()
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
        self.reset_button.clicked.connect(self._reset_scene_one)
        self.export_button.clicked.connect(self._export)
        self.controller.snapshot_changed.connect(self._refresh_snapshot)
        self.controller.state_changed.connect(self._refresh_snapshot)
        self.controller.log_message.connect(self._append_log)
        self.controller.log_message.connect(self.statusBar().showMessage)
        for widget in (self.seed_spin, self.budget_spin,
                       self.filling_iterations, self.no_improvement_spin):
            widget.valueChanged.connect(self._save_algorithm_inputs)
        self.direction_combo.currentTextChanged.connect(self._save_algorithm_inputs)

    @staticmethod
    def _default_log_path():
        project_root = Path(__file__).resolve().parents[2]
        try:
            log_dir = project_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            return log_dir / "scene1_experiments.log"
        except OSError:
            fallback = Path.cwd() / "logs"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback / "scene1_experiments.log"

    def _append_log(self, message, section=False):
        if section and self.controller.snapshot.logs:
            self.controller.snapshot.logs.append("")
        self.controller.snapshot.logs.append(self.log_page.append(message, section))

    def _show_data_page(self, name):
        if self.controller.current_id == 4 and self.scenario_four_page is not None:
            page = self.scenario_four_page
            if name == "切片与布放":
                if hasattr(page, "lower_scroll"):
                    page.lower_scroll.verticalScrollBar().setValue(0)
                return
            if name in page.data_pages:
                page.lower_stack.setCurrentWidget(page.data_pages[name])
            self._sync_navigation()
            return
        if name in self.data_pages:
            self.tabs.setCurrentWidget(self.data_pages[name])
            self.content_scroll.ensureWidgetVisible(self.tabs)

    def _sync_navigation(self, *_):
        if self.controller.current_id == 4 and self.scenario_four_page is not None:
            page = self.scenario_four_page
            for name, button in self.page_buttons.items():
                button.setChecked(page.data_pages.get(name) is page.lower_stack.currentWidget())
            return
        current = self.tabs.currentWidget()
        for name, button in self.page_buttons.items():
            button.setChecked(self.data_pages[name] is current)

    def _query(self):
        if not self._require_applied_grid():
            return
        try:
            a, b = self.query_a.value(), self.query_b.value()
            point = self.controller.query_trial(a, b)
            from app.services.result_summary import trial_description
            self._append_log(
                f"单次试验结果：{variable_label(1, 'a', '释放时间')} {point.a:g} s；"
                f"{variable_label(1, 'b', '速度')} {point.b:g} {self.speed_unit}；"
                f"结果 {point.target_value:g}（{trial_description(point.target_value)}）"
            )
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
            self.grid_info.setText(f"决策网格：{len(a)} × {len(b)} = {total}个场景 · 二值评价")
        except ValueError as exc:
            self.grid_info.setText(str(exc))

    def _reset_scene_one(self):
        if self.controller.busy or self.controller.current_id != 1:
            return
        self.controller.scenario.configure_grid(self._initial_grid)
        self.controller.configs[1] = replace(self._initial_config)
        self.budget_spin.setMaximum(len(self.controller.scenario.decision_grid.points))
        self.controller.reset()
        self._load_grid_inputs()
        self.query_a.setValue(self._initial_grid["a_min"])
        self.query_b.setValue(self._initial_grid["b_min"])
        self._append_log("场景1已重置，请配置运行参数。", section=True)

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
        for plot in (self.truth_view.canvas, self.search_view.canvas):
            plot.speed_unit = self.speed_unit
            plot.set_bounds(config.a_min, config.a_max, config.b_min, config.b_max)
            plot.set_grid(grid)
        self.truth_view.set_truth(self.controller.scenario.dataset, grid)
        self._sync_search_recommendation(self.controller.snapshot)
        self._update_search_metrics(self.controller.snapshot, max(0, self.search_view.progress.value()))
        self.query_a.setRange(config.a_min, config.a_max)
        self.query_a.setSingleStep(config.a_step)
        self.query_b.setRange(config.b_min, config.b_max)
        self.query_b.setSingleStep(config.b_step)
        size = len(grid.points)
        self.budget_spin.setMaximum(size)
        self._update_limit_info()
        if not self.controller.snapshot.filling_results:
            self.search_view.set_limit(self.controller.config)

    def _sync_search_recommendation(self, snapshot):
        self.truth_view.set_search_recommendation(
            [*snapshot.seed_results, *snapshot.filling_results],
            self.controller.scenario.decision_grid,
            finished=(snapshot.state in (RunState.COMPLETED, RunState.STOPPED)
                      and bool(snapshot.metadata.get("optimization_executed"))),
        )
        self.search_view.canvas.set_recommendation_regions(
            self.truth_view.recommendation_rectangles
        )

    def _apply_grid(self):
        if self.controller.busy or self.controller.current_id != 1:
            return False
        try:
            self.controller.apply_grid(self._grid_values())
            self._sync_plot_bounds()
            return True
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "网格参数无效", str(exc))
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
            if self.controller.start(mode):
                self._append_log(self._run_configuration(mode), section=True)
                view = self.search_view
                agent = view.run_limits[0] if mode == "fill" and view.run_limits else self.budget_spin.value()
                fill = view.filling_limit(len(self.controller.scenario.decision_grid.points),
                                          self.filling_iterations.value())
                view.run_limits = (agent, 0 if mode == "seed" else fill)
                view.set_limit(self.controller.config)
                self.content_scroll.verticalScrollBar().setValue(0)
        except ValueError as exc:
            QMessageBox.warning(
                self, "无法启动试验",
                str(exc).replace("a=", f"{variable_label(1, 'a', '释放时间')}=")
                       .replace("b=", f"{variable_label(1, 'b', '速度')}="),
            )

    def _run_configuration(self, mode):
        config = self.controller.config
        scenario = self.controller.scenario.config
        mode_name = {"seed": "强化学习初值生成", "fill": "种子填充场景优化",
                     "full": "完整优化试验"}.get(mode, mode)
        return (
            f"本轮配置：{mode_name}；{variable_label(1, 'a', '释放时间')} {scenario.a_min:g}～{scenario.a_max:g} s，"
            f"步长 {scenario.a_step:g}；{variable_label(1, 'b', '速度')} {scenario.b_min:g}～{scenario.b_max:g} {self.speed_unit}，"
            f"步长 {scenario.b_step:g}；随机种子 {config.random_seed}；"
            f"查询预算 {config.max_evaluations}；填充迭代上限 {config.filling_max_iterations}；"
            f"连续无新增上限 {config.filling_max_no_improvement}；寻优目标 {config.direction.value}"
        )

    def _update_limit_info(self):
        nodes = len(self.controller.scenario.decision_grid.points)
        budget = self.budget_spin.value()
        rounds = self.filling_iterations.value()
        fill = ProcessView.filling_limit(nodes, rounds)
        self.limit_info.setText(f"完整试验上限：智能体 {budget} + 填充 {fill} = {budget + fill} 次")
        self.limit_info.setToolTip(f"下次完整试验的填充上限：min({nodes} 个场景，1 + 4 × ({rounds} − 1))，第 1 轮仅调用初值。")

    def _save_algorithm_inputs(self, *_):
        config = self.controller.config
        config.direction = ObjectiveDirection(self.direction_combo.currentText())
        config.random_seed = self.seed_spin.value()
        config.max_evaluations = self.budget_spin.value()
        config.filling_max_iterations = self.filling_iterations.value()
        config.filling_max_no_improvement = self.no_improvement_spin.value()
        self._update_limit_info()
        if not self.controller.snapshot.filling_results:
            self.search_view.set_limit(config)

    def _select_scene(self, sid):
        if self.scenario_two_page is not None and self.scenario_two_page.busy:
            return
        if self.scenario_three_page is not None and self.scenario_three_page.busy:
            return
        if self.scenario_four_page is not None and self.scenario_four_page.busy:
            return
        if self.controller.select_scenario(sid):
            if sid == 1:
                self._load_grid_inputs()
            self._sync_navigation()

    def _update_search_metrics(self, snapshot, calls):
        zeros, ones = self.truth_view.truth_counts
        total = zeros + ones
        found = len({(p.a, p.b) for stage in (snapshot.seed_results, snapshot.filling_results)
                     for p in stage if p.target_value == 1})
        values = {
            "总场景个数": total,
            "成功场景个数": ones,
            "成功率": f"{ones / total:.2%}" if total else "—",
            "已发现成功场景个数": found,
            "成功率估计结果": f"{found / total:.2%}" if total else "—",
            "成功率估计误差": f"{abs(ones - found) / ones:.2%}" if ones else "—",
            "累计调用数字仿真次数": calls,
            "遍历性场景总个数": total,
            "数字试验效率提升": f"{(total - calls) / total:.2%}" if total else "—",
        }
        for name, value in values.items():
            self.status_values[name].setText(str(value))

    def _refresh_snapshot(self, snapshot):
        sid = self.controller.current_id
        if sid == 2:
            if self.scenario_two_page is None:
                try:
                    from scenario_02.ui.scenario_02_page import ScenarioTwoPage
                    self.scenario_two_page = ScenarioTwoPage()
                except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
                    self.content_stack.setCurrentIndex(1)
                    self.pending_label.setText(f"场景2配置加载失败\n{exc}")
                    self.scene_badge.setText("场景2 · 配置错误")
                    self.statusBar().showMessage("场景2 · 请检查数据和配置")
                    return
                self.scenario_two_scroll = QScrollArea()
                self.scenario_two_scroll.setWidgetResizable(True)
                self.scenario_two_scroll.setWidget(self.scenario_two_page)
                self.content_stack.addWidget(self.scenario_two_scroll)
                self.scenario_two_page.changed.connect(lambda: self._refresh_snapshot(self.controller.snapshot))
            self.content_stack.setCurrentWidget(self.scenario_two_scroll)
            self.scene_badge.setText(f"{scenario_name(2)} · {scenario_title(2, '二维强化学习与种子填充优化')}")
            busy = self.scenario_two_page.busy
            for key, button in self.scene_buttons.items():
                button.setChecked(key == 2)
                button.setEnabled(not busy)
            self.statusBar().showMessage(f"场景2 · {self.scenario_two_page.status.text()}")
            if self._closing and not busy:
                QTimer.singleShot(0, self.close)
            return
        if sid == 3:
            if self.scenario_three_page is None:
                try:
                    from scenario_03.ui.scenario_03_page import ScenarioThreePage
                    self.scenario_three_page = ScenarioThreePage()
                except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
                    self.content_stack.setCurrentIndex(1)
                    self.pending_label.setText(f"场景3配置加载失败\n{exc}")
                    self.scene_badge.setText("场景3 · 配置错误")
                    self.statusBar().showMessage("场景3 · 请检查数据和配置")
                    return
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(self.scenario_three_page)
                self.content_stack.addWidget(scroll)
                self.scenario_three_scroll = scroll
                self.scenario_three_page.busy_changed.connect(lambda: self._refresh_snapshot(self.controller.snapshot))
                self.scenario_three_page.status_changed.connect(self.statusBar().showMessage)
            self.content_stack.setCurrentWidget(self.scenario_three_scroll)
            self.scene_badge.setText(f"{scenario_name(3)} · {scenario_title(3, '六维强化学习与种子填充优化')}")
            busy = self.scenario_three_page.busy
            for key, button in self.scene_buttons.items():
                button.setChecked(key == 3)
                button.setEnabled(not busy)
            self.statusBar().showMessage(f"场景3 · {self.scenario_three_page.status.text()}")
            if self._closing and not busy:
                QTimer.singleShot(0, self.close)
            return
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
                self.scenario_four_page.lower_stack.currentChanged.connect(self._sync_navigation)
            self.content_stack.setCurrentWidget(self.scenario_four_scroll)
            self.scene_badge.setText(f"{scenario_name(4)} · {scenario_title(4, '五维强化学习与种子填充优化')}")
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
        name = scenario_name(sid)
        title = scenario_title(sid, "待配置")
        self.pending_label.setText(f"{name} · 待配置\n后续在此接入该场景的模型与算法")
        self.scene_badge.setText(f"{name} · {title}" if implemented else f"{name} · 待配置")
        for key, button in self.scene_buttons.items():
            button.setChecked(key == sid)
            button.setEnabled(not self.controller.busy)
        self.statusBar().showMessage(f"场景{sid} · {snapshot.state.value}" if implemented else f"场景{sid} · 待配置")
        if implemented:
            if snapshot.state == RunState.IDLE and not snapshot.seed_results:
                self.search_view.run_limits = None
            calls = self.search_view.set_search(snapshot.seed_results, snapshot.filling_results,
                                                self.controller.config)
            self._sync_search_recommendation(snapshot)
            self._update_search_metrics(snapshot, calls)
        self.table_model.set_rows(snapshot.results)
        self.seed_model.set_rows(effective_initials(snapshot.seeds, self.controller.config.evaluation_mode), snapshot.results)
        self.critical_model.set_rows(discovered_scenes(snapshot.results))
        grid = getattr(self.controller.scenario, "decision_grid", None)
        stats = summarize(snapshot, len(grid.points) if grid else 0, self.controller.config.evaluation_mode)
        self.status_values["状态"].setText(snapshot.state.value)
        self.status_values["数字试验运行次数"].setText(str(stats.trial_count))
        self.status_values["已生成初值个数"].setText(str(stats.initial_count))
        self._record_run_summary(snapshot)
        trial = next((p for p in reversed(snapshot.results) if p.stage == "single_trial"), None)
        from app.services.result_summary import trial_description
        self.query_result.setText(f"{trial.target_value:g}" if trial else "—")
        self.query_description.setText(trial_description(trial.target_value) if trial else "等待查询")
        self.query_description.setToolTip(self.query_description.text())
        busy = self.controller.busy
        self.full_run_button.setEnabled(implemented and not busy)
        if hasattr(self, "search_view"):
            self.search_view.full_button.setEnabled(implemented and not busy)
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
                self._append_log(f"试验结果已导出：{output}")
            except Exception as exc:
                QMessageBox.warning(self, "导出失败", "请检查输出目录权限或运行记录。")

    def _record_run_summary(self, snapshot):
        if snapshot is getattr(self, "_summary_snapshot", None):
            return
        if snapshot.state not in (RunState.SEED_READY, RunState.COMPLETED,
                                  RunState.STOPPED, RunState.ERROR):
            return
        if not snapshot.results and snapshot.state != RunState.ERROR:
            return
        self._summary_snapshot = snapshot
        grid = self.controller.scenario.decision_grid
        evaluated = [p for p in snapshot.results if p.stage != "single_trial"]
        failed = sum(p.target_value == 0 for p in evaluated)
        succeeded = sum(p.target_value == 1 for p in evaluated)
        unique_success = len({(p.a, p.b) for p in evaluated if p.target_value == 1})
        total = len(grid.points)
        truth_success = self.truth_view.truth_counts[1]
        termination = snapshot.metadata.get("termination_reason", "—")
        rate = f"{succeeded / len(evaluated):.2%}" if evaluated else "—"
        truth_rate = f"{truth_success / sum(self.truth_view.truth_counts):.2%}" \
            if sum(self.truth_view.truth_counts) else "—"
        self._append_log(
            f"本轮实验结果：状态 {snapshot.state.value}；理论场景 {total} 个；"
            f"实际评估 {len(evaluated)} 次；失败场景 {failed} 个；成功场景 {succeeded} 个；"
            f"成功率 {rate}；已发现成功场景 {unique_success} 个；真值成功率 {truth_rate}；"
            f"累计调用数字仿真次数 {sum(not p.cache_hit for p in evaluated)} 次；"
            f"初值 {len(snapshot.seeds)} 个；最高得分 {snapshot.best_score:g}；"
            f"终止原因 {termination}"
        )

    def closeEvent(self, event):
        if self.scenario_two_page is not None and self.scenario_two_page.busy:
            self._closing = True
            self.scenario_two_page.stop()
            event.ignore()
        elif self.scenario_three_page is not None and self.scenario_three_page.busy:
            self._closing = True
            self.scenario_three_page.stop()
            event.ignore()
        elif self.scenario_four_page is not None and self.scenario_four_page.busy:
            self._closing = True
            self.scenario_four_page.stop()
            event.ignore()
        elif self.controller.busy:
            self._closing = True
            self.controller.stop()
            event.ignore()
        else:
            event.accept()
