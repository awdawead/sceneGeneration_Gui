"""First GUI page for scenario 03, using only the independent proxy workflow."""

import csv
import json
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from threading import Event, Thread

from PyQt6.QtCore import QTimer, QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
    QGroupBox, QProgressBar, QFileDialog, QHeaderView,
)

from app.ui.widgets.experiment_log import ExperimentLog
from app.ui.widgets.parameter_panel import ParameterPanel
from app.ui.widgets.visuals import section_heading, tech_icon, StatusDecoration
from ..domain import ROOT, SEARCH_CONFIG, VARIABLE_NAMES, ScenarioThreeDomain
from app.services.scenario_labels import entity_label
from ..rl_boundary.search_boundary import search
from ..seed_filling.search import GLOBAL_MISSES_PER_ORDER, fill, write_outputs
from .point_details import PointDetails, PointDetailsDialog
from .position_plot import DecisionSlicePlot


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def _csv_writer(path, headers, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


LOG_PATH = ROOT.parent / "logs" / "scene3_experiments.log"
FILL_STAGES = {"permutation": "位置换序", "local": "邻域填充", "global": "全局抽查"}
FILL_REASONS = {
    "exhausted": "已评估全部有效场景",
    "no_improvement": f"各剩余位置顺序连续抽查 {GLOBAL_MISSES_PER_ORDER} 次无新增",
    "query_limit": "达到填充调用上限",
    "iteration_limit": "达到填充迭代上限",
    "stopped": "用户停止",
    "seed_only": "仅生成初值",
    "no_boundary": "未找到边界初值",
}


class ScenarioThreeWorker:
    def __init__(self, *, config, target_label, seed, max_steps, filling_budget):
        self.config = config
        self.target_label = target_label
        self.seed = seed
        self.max_steps = max_steps
        self.filling_budget = filling_budget
        self.stop_requested = Event()
        self.gate = Event()
        self.gate.set()
        self.result = None
        self.error = None

    def stop(self):
        self.stop_requested.set()
        self.gate.set()

    def _check_stop(self):
        self.gate.wait()
        return self.stop_requested.is_set()

    def run(self):
        try:
            space_config_path = self.config["space_config"]
            data_path = self.config["data_path"]
            domain = self.config["domain"]
            output_root = ROOT / "outputs"
            output_root.mkdir(parents=True, exist_ok=True)
            run_dir = output_root / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
            run_dir.mkdir(parents=True, exist_ok=False)
            effective = {
                "target_label": self.target_label,
                "seed": self.seed,
                "max_steps": self.max_steps,
                "filling_max_queries": self.filling_budget,
                "filling_max_iterations": self.config["max_iterations"],
                "ranges": dict(zip(VARIABLE_NAMES, self.config["ranges"])),
                "position_indices": domain.position_indices,
                "valid_scenarios": len(domain.valid_states),
                "model_path": str(self.config["model_path"].resolve()),
                "decision_space_path": str(data_path.resolve()),
                "decision_space_config_path": str(space_config_path.resolve()),
                "source_search_config": str(self.config["search_config"].resolve()),
            }
            (run_dir / "effective_config.json").write_text(
                json.dumps(effective, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.gate.wait()
            if self.stop_requested.is_set():
                return
            boundary = self.config.get("boundary") or search(
                self.config["model_path"], config=self.config["search_config"],
                data=data_path, seed=self.seed, max_steps=self.max_steps,
                target_label=self.target_label, domain=domain,
            )
            boundary_path = run_dir / "boundary_search.json"
            boundary_path.write_text(json.dumps(boundary, ensure_ascii=False, indent=2), encoding="utf-8")
            trajectory_rows = []
            visited = set()
            for step, item in enumerate(boundary.get("trajectory", [])):
                state = tuple(item["state_index"])
                visited.add(state)
                ids = domain.state_to_position_ids(state)
                coords = domain.state_to_coordinates(state)
                trajectory_rows.append({
                    "step": step, "i1": state[0], "i2": state[1], "i3": state[2],
                    "point_id_1": ids[0], "point_id_2": ids[1], "point_id_3": ids[2],
                    "longitude_1": coords[0], "latitude_1": coords[1],
                    "longitude_2": coords[2], "latitude_2": coords[3],
                    "longitude_3": coords[4], "latitude_3": coords[5],
                    "label": item.get("label", ""), "unique_queried_states": len(visited),
                })
            _csv_writer(run_dir / "search_trajectory.csv", list(trajectory_rows[0]) if trajectory_rows else
                        ["step", "i1", "i2", "i3"], trajectory_rows)

            pair = boundary.get("boundary_pair") or {}
            seed_record = pair.get("target_side")
            seeds = []
            if seed_record:
                seeds.append({
                    "seed_id": "boundary_target_seed",
                    "target_label": self.target_label,
                    "i1": seed_record["state_index"][0], "i2": seed_record["state_index"][1],
                    "i3": seed_record["state_index"][2],
                    "point_ids": "/".join(seed_record["point_ids"]),
                })
            _csv_writer(run_dir / "boundary_seeds.csv",
                        ["seed_id", "target_label", "i1", "i2", "i3", "point_ids"], seeds)
            filling = None
            self.gate.wait()
            if seed_record and not self.config["seed_only"] and not self.stop_requested.is_set():
                filling = fill(
                    domain, tuple(seed_record["state_index"]), target_label=self.target_label,
                    max_queries=self.filling_budget, max_iterations=self.config["max_iterations"],
                    boundary=boundary, seed_id="boundary_target_seed",
                    random_seed=self.seed, should_stop=self._check_stop,
                )
                write_outputs(filling, domain, run_dir / "filling", boundary_path=boundary_path)
                source_csv = run_dir / "filling" / "critical_scenarios.csv"
                source_report = run_dir / "filling" / "seed_filling_report.json"
                (run_dir / "critical_scenarios.csv").write_bytes(source_csv.read_bytes())
                (run_dir / "seed_filling_report.json").write_bytes(source_report.read_bytes())
            else:
                filling = {"target_label": self.target_label, "seed_count": len(seeds),
                           "termination_reason": "seed_only" if seed_record else "no_boundary",
                           "critical_scene_count": 0, "new_query_count": 0,
                           "budget_reached": False, "unique_queried_states": 0}
                _csv_writer(run_dir / "critical_scenarios.csv", ["label"], [])
                (run_dir / "seed_filling_report.json").write_text(
                    json.dumps(filling, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            metadata = {
                "scenario_id": 3, "created_at": datetime.now().isoformat(timespec="seconds"),
                "target_label": self.target_label, "model_path": effective["model_path"],
                "boundary_success": boundary.get("success", False),
                "boundary_steps": boundary.get("steps", 0), "output_dir": str(run_dir.resolve()),
            }
            (run_dir / "report_metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            self.gate.wait()
            self.result = {"run_dir": run_dir, "boundary": boundary, "filling": filling}
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"


class ScenarioThreePage(QWidget):
    busy_changed = pyqtSignal()
    status_changed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("experimentPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.root = ROOT
        self.searcher_name = entity_label(3, "searcher", "搜索者")
        self.search_config_path = SEARCH_CONFIG
        self.search_config = _read_json(self.search_config_path)
        self.space_config_path = _resolve(self.root, self.search_config["decision_space_config_path"])
        self.data_path = _resolve(self.root, self.search_config["decision_space_path"])
        self.model_path = _resolve(self.root, self.search_config["model_path"])
        self.filling_config_path = self.root / "assets" / "configs" / "seed_filling_config.json"
        self.domain = ScenarioThreeDomain(self.space_config_path, decision_space_path=self.data_path)
        self.full_domain = self.domain
        self.applied_ranges = self.domain.default_ranges()
        self.total = len(self.domain.state_labels)
        self.ones = sum(self.domain.state_labels.values())
        self.worker = None
        self.worker_thread = None
        self.poll = QTimer(self)
        self.poll.setInterval(40)
        self.poll.timeout.connect(self._run_worker)
        self.run_dir = None
        self.point_dialog = None
        self.visual_searcher = 2
        self.visual_state = [0, 1, 2]
        self.trial_count = 0
        self._build_ui()
        self._set_domain(self.full_domain, self.applied_ranges)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        controls = QFrame(); controls.setObjectName("card")
        control_layout = QHBoxLayout(controls)
        self.position_names = [
            f"{pt['point_id']}    经度 {float(pt['longitude']):.8f}°    纬度 {float(pt['latitude']):.8f}°"
            for pt in self.domain.positions
        ]
        single = QGroupBox("单次试验")
        grid = QGridLayout(single)
        self.single_boxes = []
        for i in range(3):
            box = QComboBox()
            box.addItems(self.position_names)
            box.setCurrentIndex(i)
            grid.addWidget(QLabel(f"{self.searcher_name}{i+1}"), i, 0)
            grid.addWidget(box, i, 1, 1, 2)
            self.single_boxes.append(box)
        self.trial_button = trial = QPushButton("运行单次试验")
        trial.clicked.connect(self._trial)
        self.trial_result = QLabel("结果：—")
        grid.addWidget(trial, 3, 0, 1, 2)
        grid.addWidget(self.trial_result, 3, 2)
        run_group = QGroupBox("优化试验")
        run_buttons = QVBoxLayout(run_group)
        control_layout.addWidget(single, 4)
        control_layout.addWidget(run_group, 4)
        control_layout.addStretch(2)
        parameters = self._parameter_panel()
        self.start_button = QPushButton("运行完整试验")
        self.start_button.setObjectName("primary")
        self.start_button.setIcon(tech_icon("play"))
        self.start_button.clicked.connect(lambda: self.start())
        self.stop_button = QPushButton("停止", icon=tech_icon("stop"))
        self.stop_button.clicked.connect(self.stop)
        self.reset_button = QPushButton("重置", icon=tech_icon("reset"))
        self.reset_button.clicked.connect(self.reset)
        self.defaults = [self.target_combo.currentIndex(), *(w.value() for w in self.inputs[1:])]
        self.seed_button = QPushButton("强化学习初值生成")
        self.fill_button = QPushButton("种子填充场景优化")
        self.seed_button.clicked.connect(lambda: self.start("seed"))
        self.fill_button.clicked.connect(lambda: self.start("fill"))
        for button in (self.seed_button, self.fill_button, self.start_button):
            run_buttons.addWidget(button)
        actions = QHBoxLayout()
        self.pause_button = QPushButton("暂停", icon=tech_icon("pause"))
        self.resume_button = QPushButton("继续", icon=tech_icon("play"))
        self.pause_button.clicked.connect(lambda: self._pause(True))
        self.resume_button.clicked.connect(lambda: self._pause(False))
        for button in (self.pause_button, self.resume_button, self.stop_button, self.reset_button):
            actions.addWidget(button)
        run_buttons.addLayout(actions)
        self.export_button = QPushButton("导出试验结果", icon=tech_icon("export"))
        self.export_button.clicked.connect(self._export)
        run_buttons.addWidget(self.export_button)
        self.seed_spin.valueChanged.connect(self._invalidate_seed)
        self.steps_spin.valueChanged.connect(self._invalidate_seed)

        plots = QHBoxLayout(); plots.setSpacing(8)
        truth_card = QFrame(); truth_card.setObjectName("card")
        truth_layout = QVBoxLayout(truth_card)
        truth_layout.addWidget(section_heading("二维真值切片", "layers"))
        self.truth_plot = DecisionSlicePlot(self.domain, truth=True)
        self.truth_plot.point_clicked.connect(lambda index: self._show_slice_point(index, self.truth_plot))
        truth_layout.addWidget(self.truth_plot, 1)
        truth_hint = QLabel("蓝点：失败场景 · 粉点：成功场景 · 灰点：位置重叠 · 点击点位查看布放信息")
        truth_hint.setObjectName("muted")
        self.fixed_summary = QLabel()
        self.truth_summary = QLabel()
        self.truth_footer = QWidget()
        footer = QVBoxLayout(self.truth_footer)
        footer.setContentsMargins(0, 0, 0, 0)
        for widget in (self.fixed_summary, self.truth_summary, truth_hint):
            footer.addWidget(widget)
        truth_layout.addWidget(self.truth_footer)
        plots.addWidget(truth_card, 1)

        search_card = QFrame(); search_card.setObjectName("card")
        search_layout = QVBoxLayout(search_card)
        heading = section_heading("搜索过程结果", "chart")
        self.full_header_button = QPushButton("运行完整实验")
        self.full_header_button.setObjectName("primary")
        heading.layout().addWidget(self.full_header_button)
        self.locate_button = QPushButton("查看搜索切片")
        self.locate_button.clicked.connect(self._locate_latest)
        self.full_header_button.clicked.connect(self.start_button.click)
        heading.layout().addWidget(self.locate_button)
        self.save_slice_button = QPushButton("保存当前关键场景切片")
        self.save_slice_button.setEnabled(False)
        self.save_slice_button.setToolTip("完整实验运行结束后可保存当前切片")
        self.save_slice_button.clicked.connect(self._save_current_critical_slice)
        heading.layout().addWidget(self.save_slice_button)
        search_layout.addWidget(heading)
        self.search_plot = DecisionSlicePlot(self.domain)
        self.search_plot.point_clicked.connect(lambda index: self._show_slice_point(index, self.search_plot))
        search_layout.addWidget(self.search_plot, 1)
        self.status = QLabel("空闲"); self.status.setObjectName("progressText")
        self.summary = QLabel("等待开始优化")
        self.summary.setWordWrap(True)
        search_footer = QWidget()
        footer = QVBoxLayout(search_footer)
        footer.setContentsMargins(0, 0, 0, 0)
        self.progress_text = QLabel()
        self.progress = QProgressBar()
        self.progress.setFixedHeight(21)
        legend = QLabel("绿框：智能体起点 · 白菱形：智能体末点 · 金环：填充起点")
        legend.setObjectName("muted")
        for widget in (self.progress_text, self.progress, legend):
            footer.addWidget(widget)
        search_layout.addWidget(search_footer)
        for widget in (self.truth_footer, search_footer):
            widget.setFixedHeight(max(self.truth_footer.sizeHint().height(), search_footer.sizeHint().height()))
        self.point_details = PointDetails(self.domain)
        plots.addWidget(search_card, 1)
        layout.addLayout(plots, 1)

        self.log_page = ExperimentLog(LOG_PATH)

        self.tabs = QTabWidget()
        status_card = QFrame(); status_card.setObjectName("card")
        status_layout = QHBoxLayout(status_card)
        self.metrics = []
        self.metric_labels = []
        for title, names in (
            ("真值", ("遍历性场景总次数", "成功场景次数", "成功率真值")),
            ("搜索结果", ("已发现成功场景次数", "成功率估计结果", "成功率估计误差")),
            ("试验效率", ("仿真试验调用次数", "遍历性试验总次数", "数字试验效率提升")),
            ("运行概况", ("状态", "数字试验运行次数", "已生成初值个数")),
        ):
            group = QGroupBox(title)
            grid = QGridLayout(group)
            for i, name in enumerate(names):
                value = self.status if name == "状态" else QLabel()
                label = QLabel(name)
                self.metric_labels.append((label, name))
                grid.addWidget(label, i, 0)
                grid.addWidget(value, i, 1, Qt.AlignmentFlag.AlignRight)
                self.metrics.append(value)
            status_layout.addWidget(group, 4)
        status_layout.addWidget(StatusDecoration(), 1)
        headers = ["序号", "阶段", "决策步/轮次"]
        for i in range(1, 4):
            headers.extend([f"{self.searcher_name}{i}", f"{self.searcher_name}{i}经度(°)", f"{self.searcher_name}{i}纬度(°)"])
        headers.append("结果")
        self.process_table = self._table(headers)
        self.seed_table = self._table(headers)
        self.critical_table = self._table(headers)

        self.critical_table.cellClicked.connect(self._select_critical_row)
        self.visual_settings = self._visual_settings_panel()
        for page, icon, title in (
            (controls, "play", "运行控制"), (status_card, "pulse", "技术指标"),
            (parameters, "settings", "参数配置"), (self.visual_settings, "layers", "可视化设置"),
            (self.process_table, "chart", "优化过程数据"), (self.seed_table, "target", "已确认种子"),
            (self.critical_table, "layers", "关键场景集合"), (self.log_page, "log", "运行日志"),
        ):
            self.tabs.addTab(page, tech_icon(icon), title)
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.setFixedHeight(max(265, max(self.tabs.widget(i).sizeHint().height() for i in range(4)) + self.tabs.tabBar().sizeHint().height() + 8))
        layout.addWidget(self.tabs)

    def _parameter_panel(self):
        filling = _read_json(self.filling_config_path)
        limits = filling.get("gui", filling)
        steps = int(self.search_config.get("max_steps", 200))
        settings = (
            ("随机种子", "seed", int(self.search_config.get("seed", 40)), 0, 999999),
            ("决策步数上限", "max_steps", steps, 1, 100000),
            ("填充迭代上限", "max_iterations", int(limits.get("max_iterations", 6000)), 1, 1000000),
            ("填充调用上限", "max_queries", int(limits.get("max_queries", 6000)), 1, 1000000),
        )
        panel = ParameterPanel(
            VARIABLE_NAMES, self.applied_ranges, settings,
            int(self.search_config.get("target_label", 1)),
            on_edit=self._update_controls, on_apply=self.apply_domain,
            on_target=self._target_changed,
            hint="经纬度按已有位置配对。间隔为0时保留范围内所有位置。",
        )
        self.parameters = panel
        self.domain_inputs = panel.domain_inputs
        self.domain_title = panel.domain_title
        self.limit_hint = panel.limit_info
        self.apply_button = panel.apply_button
        self.target_combo = panel.target_box
        self.seed_spin = panel.settings["seed"]
        self.steps_spin = panel.settings["max_steps"]
        self.iterations_spin = panel.settings["max_iterations"]
        self.budget_spin = panel.settings["max_queries"]
        self.inputs = (self.target_combo, self.seed_spin, self.steps_spin,
                       self.iterations_spin, self.budget_spin)
        self.budget_spin.setToolTip("位置换序、邻域填充和全局抽查共用此上限。")
        self.iterations_spin.setToolTip("填充阶段每次迭代检查一个场景。")
        self.budget_spin.valueChanged.connect(self._update_progress)
        self.iterations_spin.valueChanged.connect(self._update_progress)
        return panel

    def _target_changed(self):
        self._reset_view()
        self.status_changed.emit("场景3 · 空闲")

    def _update_controls(self):
        if not hasattr(self, "parameters"):
            return
        pending = self.parameters.domain_values() != self.applied_ranges
        ready = not self.busy and not pending
        self.parameters.setEnabled(not self.busy)
        for widget in (self.start_button, self.full_header_button, self.seed_button, self.trial_button, *self.single_boxes):
            widget.setEnabled(ready)
        self.fill_button.setEnabled(ready and self.cached_boundary is not None)
        self.save_slice_button.setEnabled(
            ready and getattr(self, "full_experiment_completed", False)
        )
        counts = " × ".join(str(len(axis)) for axis in self.domain.position_indices)
        self.domain_title.setText(
            "取值域尚未应用，请点击“应用取值域”。" if pending else
            f"六维取值域：{counts} 个位置组合，排除重叠后共 {self.total:,} 个场景"
        )

    def apply_domain(self):
        if self.busy:
            return False
        ranges = self.parameters.domain_values()
        if ranges == self.applied_ranges:
            return True
        try:
            domain = self.full_domain.restricted(ranges)
        except ValueError as exc:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(self, "取值域无效", str(exc))
            return False
        self._set_domain(domain, ranges)
        self.log_page.append(f"已应用取值域，有效场景 {self.total} 个。")
        return True

    def _set_domain(self, domain, ranges):
        self.domain = domain
        self.applied_ranges = ranges
        self.total = len(domain.state_labels)
        self.ones = sum(domain.state_labels.values())
        if hasattr(self, "truth_plot"):
            for view in (self.truth_plot, self.search_plot, self.point_details):
                view.domain = domain
        self.visual_state = list(domain.valid_states[0])
        preferred = {str(point["point_id"]).upper(): index
                     for index, point in enumerate(domain.positions)}
        first, second = preferred.get("P19"), preferred.get("P20")
        default_slice = next((state for state in domain.valid_states
                              if state[0] == first and state[1] == second), None)
        if default_slice is not None:
            self.visual_state = list(default_slice)
        for index, allowed in enumerate(domain.position_indices):
            for combo in (self.fixed_combos[index], self.single_boxes[index]):
                combo.blockSignals(True)
                combo.clear()
                for point_index in allowed:
                    combo.addItem(self.position_names[point_index], point_index)
                combo.setCurrentIndex(combo.findData(self.visual_state[index]))
                combo.blockSignals(False)
        if hasattr(self, "parameters"):
            for row, values in zip(self.domain_inputs, ranges):
                for key, box in row.items():
                    box.blockSignals(True)
                    box.setValue(values[key])
                    box.blockSignals(False)
        self._reset_view()

    def _visual_settings_panel(self):
        panel = QFrame(); panel.setObjectName("card")
        layout = QHBoxLayout(panel)
        display = QGroupBox("显示维度")
        fixed = QGroupBox("固定维度")
        fixed.setToolTip("仅改变显示，不影响搜索")
        layout.addWidget(display, 4)
        layout.addWidget(fixed, 6)
        layout.addStretch(2)
        form = QGridLayout(display)
        positions = QGridLayout(fixed)
        form.addWidget(QLabel("X 轴"), 1, 0)
        form.addWidget(QLabel("初始经度 (°)"), 1, 1)
        form.addWidget(QLabel("Y 轴"), 2, 0)
        form.addWidget(QLabel("初始纬度 (°)"), 2, 1)


        form.addWidget(QLabel("显示搜索者"), 0, 0)
        self.display_combo = QComboBox()
        self.display_combo.addItems([f"{self.searcher_name}{i}" for i in range(1, 4)])
        self.display_combo.setCurrentIndex(self.visual_searcher)
        self.display_combo.currentIndexChanged.connect(self._visual_changed)
        form.addWidget(self.display_combo, 0, 1)
        self.fixed_combos = []
        for index in range(3):
            positions.addWidget(QLabel(f"{self.searcher_name}{index + 1} 固定位置"), index + 1, 0)
            combo = QComboBox()
            for point_index in self.domain.position_indices[index]:
                combo.addItem(self.position_names[point_index], point_index)
            combo.setCurrentIndex(combo.findData(self.visual_state[index]))
            combo.currentIndexChanged.connect(lambda _, index=index: self._fixed_changed(index))
            self.fixed_combos.append(combo)
            positions.addWidget(combo, index + 1, 1)

        self._visual_changed(self.visual_searcher)
        return panel

    @staticmethod
    def _table(headers):
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setAlternatingRowColors(True)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setStyleSheet(
            "QTableWidget { background: #041d30; alternate-background-color: #08283d; "
            "color: #d3e8f4; gridline-color: #173b51; border: none; }"
            "QHeaderView::section { background: #10354d; color: #e0f2fe; padding: 7px; "
            "border: none; border-bottom: 1px solid #286079; }"
        )
        return table

    def _reset_view(self):
        self.full_experiment_completed = False
        self.save_slice_button.setEnabled(False)
        self.run_dir = None
        self._invalidate_seed()
        self.export_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.boundary_calls = self.filling_calls = 0
        self.status.setText("空闲")
        self.status.setToolTip("")
        self.summary.setText("等待开始优化")
        self._update_controls()
        self.process_table.setRowCount(0); self.seed_table.setRowCount(0); self.critical_table.setRowCount(0)
        self.search_plot.observed.clear()
        self.search_plot.set_search_state()
        self.latest_state = None
        self.locate_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self._refresh_slice()
        self.point_details.clear()

    def _visual_changed(self, index):
        self.visual_searcher = int(index)
        for position, combo in enumerate(self.fixed_combos):
            combo.setEnabled(position != self.visual_searcher)
        self._refresh_slice()

    def _fixed_changed(self, index):
        self.visual_state[index] = self.fixed_combos[index].currentData()
        self._refresh_slice()

    def _refresh_slice(self):
        if not hasattr(self, "truth_plot"):
            return
        state = tuple(self.visual_state)
        self.truth_plot.set_slice(self.visual_searcher, state)
        self.search_plot.set_slice(self.visual_searcher, state)
        fixed = [
            f"{self.searcher_name}{i + 1}：{self.position_names[value]}"
            for i, value in enumerate(state) if i != self.visual_searcher
        ]
        self.fixed_summary.setText(" · ".join(
            f"{self.searcher_name}{i+1} {pt['point_id']} ({float(pt['longitude']):.6f}°, {float(pt['latitude']):.6f}°)"
            for i, idx in enumerate(state) if i != self.visual_searcher
            for pt in [self.domain.positions[idx]]
        ))
        self.fixed_summary.setToolTip("\n".join(fixed))
        labels = [
            self.domain.state_labels.get(self.truth_plot._state_for_index(i))
            for i in self.domain.position_indices[self.visual_searcher]
        ]
        zeros, ones = labels.count(0), labels.count(1)
        target = self.target_combo.currentData()
        count = ones if target else zeros
        ratio = f"{count / (zeros + ones):.2%}" if zeros + ones else "—"
        self.truth_summary.setText(
            f"当前切片 {len(labels)} 个点　失败 {zeros}　成功 {ones}　"
            f"{'成功率' if target else '失败率'} {ratio}"
        )
        self._update_progress()

    def _save_current_critical_slice(self):
        """Save discoveries matching this experiment's target and fixed UUVs."""
        if self.busy or not getattr(self, "full_experiment_completed", False):
            return
        if not hasattr(self, "search_plot"):
            return
        if self.run_dir is not None:
            output_dir = self.run_dir
        else:
            output_dir = ROOT / "outputs" / "manual_slices"
            output_dir.mkdir(parents=True, exist_ok=True)
        display_id = self.domain.positions[self.visual_state[self.visual_searcher]]["point_id"]
        fixed_ids = [
            self.domain.positions[self.visual_state[index]]["point_id"]
            for index in range(3) if index != self.visual_searcher
        ]
        filename = (
            f"critical_slice_UUV{self.visual_searcher + 1}_{display_id}_"
            f"fixed_{'_'.join(fixed_ids)}.png"
        )
        path = output_dir / filename
        self.search_plot.set_slice(self.visual_searcher, tuple(self.visual_state))
        target = self.target_label
        count = sum(label == target and self.search_plot.in_slice(state)
                    for state, label in self.search_plot.observed.items())
        if self.search_plot.save_png(path, mark_fixed=True, only_critical_zero=True,
                                     critical_label=target, export_style=True):
            self.log_page.append(f"已保存当前搜索结果关键场景切片（结果{target}，共{count}个）：{path}")
        else:
            self.log_page.append("当前关键场景切片保存失败，请检查输出目录。")

    def _update_progress(self):
        if not hasattr(self, "progress"):
            return
        boundary_calls = getattr(self, "boundary_calls", 0)
        filling_calls = getattr(self, "filling_calls", 0)
        target = self.target_label if self.busy or self.run_dir else self.target_combo.currentData()
        in_slice = sum(self.search_plot.in_slice(state) for state in self.search_plot.observed)
        calls = boundary_calls + filling_calls
        self.progress_text.setText(
            f"累计调用：{calls} 次 · 智能体 {boundary_calls} + 填充 {filling_calls}"
            f" · 目标 {target} · 当前切片 {in_slice} 点"
        )
        limit = getattr(self, "run_limit", 0) if self.busy or self.run_dir else 0
        limit = limit or self.steps_spin.value() + 1 + min(
            self.budget_spin.value(), self.iterations_spin.value()
        )
        found = sum(label == target for label in self.search_plot.observed.values())
        n = self.total
        expected = self.ones if target else n - self.ones
        values = (n, expected, f"{expected/n:.2%}", found, f"{found/n:.2%}",
                  f"{abs(expected-found)/expected:.2%}" if expected else "—",
                  calls, n, f"{1-calls/n:.2%}", None, calls + self.trial_count, self.seed_table.rowCount())
        for label, name in self.metric_labels:
            label.setText(name if target else name.replace("成功", "失败"))
        for widget, value in zip(self.metrics, values):
            if value is not None:
                widget.setText(str(value))
        fill_limit = min(self.budget_spin.value(), self.iterations_spin.value())
        self.limit_hint.setText(
            f"完整试验上限：智能体 {self.steps_spin.value()+1} + 填充 {fill_limit} = "
            f"{self.steps_spin.value()+1+fill_limit} 次"
        )
        self.progress.setRange(0, limit)
        self.progress.setValue(min(calls, limit))
        if self.busy and not self.run_dir:
            self.progress.setFormat("正在运行边界搜索与种子填充…")
        else:
            self.progress.setFormat(f"累计实际调用 / 理论调用上限   {calls} / {limit} 次  ({calls / limit:.2%})")
        self.progress.setToolTip("强化学习搜索和位置换序、邻域填充、全局抽查共用实验预算。")

    @property
    def busy(self):
        return self.worker is not None

    def _trial(self):
        state = tuple(box.currentData() for box in self.single_boxes)
        result = self.domain.state_labels.get(state, "位置重叠")
        self.trial_result.setText(f"结果：{result}")
        if state in self.domain.state_labels:
            self.trial_count += 1
            self._show_state_slice(state)

    def _invalidate_seed(self):
        self.cached_boundary = None
        self.fill_button.setEnabled(False)

    def _pause(self, paused):
        if not self.worker:
            return
        if paused:
            self.worker.gate.clear()
        else:
            self.worker.gate.set()
        self.pause_button.setEnabled(not paused)
        self.resume_button.setEnabled(paused)
        self.status.setText("阶段结束后暂停" if paused else "运行中")
        self.status_changed.emit("场景3 · " + self.status.text())

    def _export(self):
        from shutil import copytree
        folder = QFileDialog.getExistingDirectory(self, "导出试验结果")
        if folder:
            try:
                dest = Path(folder) / self.run_dir.name
                if self.run_dir.resolve() in dest.resolve().parents:
                    raise ValueError("请选择本次运行目录之外的位置")
                copytree(self.run_dir, dest)
                self.log_page.append(f"结果已导出：{dest}")
            except (OSError, ValueError) as exc:
                self.log_page.append(f"导出失败：{exc}")
            self.tabs.setCurrentWidget(self.log_page)

    def start(self, mode="full"):
        if self.busy:
            return
        if self.parameters.domain_values() != self.applied_ranges:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "参数尚未应用", "请先应用取值域，再运行试验。")
            return
        previous = self.cached_boundary if mode == "fill" else None
        if mode == "fill" and not previous:
            return
        self._reset_view()
        self.run_mode = mode
        self.pause_button.setEnabled(True)
        self.target_label = self.target_combo.currentData()
        self.run_limit = self.steps_spin.value() + 1
        if mode != "seed":
            self.run_limit += min(self.budget_spin.value(), self.iterations_spin.value())
        name = {"full": "完整优化试验", "seed": "强化学习初值生成", "fill": "种子填充场景优化"}[mode]
        self.log_page.append(
            f"本轮配置：{name}，关键场景目标 {self.target_combo.currentText()}，有效场景 {self.total} 个",
            section=True,
        )
        self.log_page.append("算法参数：" + "，".join(
            f"{label} {widget.value()}" for label, widget in (
                ("随机种子", self.seed_spin), ("决策步数上限", self.steps_spin),
                ("填充迭代上限", self.iterations_spin), ("填充调用上限", self.budget_spin)
            )
        ))
        self.log_page.append("六维取值域：" + "，".join(
            f"{name} {values['minimum']:.12g}～{values['maximum']:.12g}"
            for name, values in zip(VARIABLE_NAMES, self.applied_ranges)
        ))
        self.worker = ScenarioThreeWorker(
            config={"search_config": self.search_config_path, "space_config": self.space_config_path,
                    "domain": self.domain, "ranges": self.applied_ranges,
                    "max_iterations": self.iterations_spin.value(),
                    "boundary": previous, "seed_only": mode == "seed",
                    "data_path": self.data_path, "model_path": self.model_path},
            target_label=self.target_label, seed=self.seed_spin.value(),
            max_steps=self.steps_spin.value(), filling_budget=self.budget_spin.value(),
        )
        self.status.setText("运行中")
        self._update_controls()
        self.stop_button.setEnabled(True)
        self.reset_button.setEnabled(False)
        self._update_progress()
        self.busy_changed.emit(); self.status_changed.emit("场景3 · 运行中")
        self.worker_thread = Thread(target=self.worker.run)
        self.worker_thread.start()
        self.poll.start()

    def _run_worker(self):
        worker = self.worker
        if worker is None or self.worker_thread.is_alive():
            return
        self.poll.stop()
        try:
            if worker.stop_requested.is_set():
                self.status.setText("已停止")
            elif worker.result is not None:
                self._on_finished(worker.result)
            else:
                self._on_failed(worker.error or "运行失败")
        except Exception:
            self._on_failed(traceback.format_exc())
        finally:
            self._release_worker()

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.pause_button.setEnabled(False)
            self.resume_button.setEnabled(False)
            self.status.setText("正在停止 · 等待当前阶段结束")

    def reset(self):
        if self.busy:
            self.stop()
            return
        self.target_combo.setCurrentIndex(self.defaults[0])
        for widget, value in zip(self.inputs[1:], self.defaults[1:]):
            widget.setValue(value)
        for i, box in enumerate(self.single_boxes):
            box.setCurrentIndex(box.findData(i))
            self.fixed_combos[i].setCurrentIndex(self.fixed_combos[i].findData(i))
        self.display_combo.setCurrentIndex(2)
        self.trial_result.setText("结果：—")
        self._set_domain(self.full_domain, self.full_domain.default_ranges())
        self.busy_changed.emit()

    def _on_finished(self, payload):
        self.run_dir = Path(payload["run_dir"])
        boundary = payload["boundary"]
        filling = payload["filling"]
        self._show_trajectory(boundary)
        self.search_plot.observed.update(
            (tuple(item["state"]), item["label"]) for item in filling.get("history", [])
        )
        self.boundary_calls = boundary["unique_queried_states"]
        self.filling_calls = filling["new_query_count"]
        self._update_progress()
        self.status.setText("已停止" if self.worker.stop_requested.is_set() else "已完成")
        self.summary.setText(
            f"边界搜索：{'已找到' if boundary.get('success') else '未找到'} · "
            f"已生成初值个数：{filling.get('seed_count', 0)} · "
            f"关键场景：{filling.get('critical_scene_count', 0)} · "
            f"种子填充调用次数：{filling.get('new_query_count', 0)} · "
            f"停止原因：{FILL_REASONS.get(filling.get('termination_reason'), '未知')}"
        )
        self.log_page.append(f"结果已保存：{self.run_dir}")
        self._load_output_tables(self.run_dir, boundary, filling)
        self.log_page.append(
            f"本轮实验结果：{self.summary.text()}，累计实际调用 "
            f"{self.boundary_calls + self.filling_calls} 次，去重后已评估 "
            f"{len(self.search_plot.observed)} 个场景"
        )
        if filling.get("strategy_counts"):
            counts = filling["strategy_counts"]
            self.log_page.append("填充阶段：" + "，".join(
                f"{FILL_STAGES.get(key, key)} {value} 次" for key, value in counts.items()
            ))
        if self.seed_table.rowCount():
            self.cached_boundary = boundary
        self.export_button.setEnabled(True)
        self._update_progress()
        self.search_plot.update()
        if not self.search_plot.save_png(self.run_dir / "scenario_03_result.png",
                                         mark_fixed=False, export_style=False):
            self.log_page.append("结果图保存失败，请检查输出目录。")
        try:
            # The exported reference image always uses the requested fixed
            # arrangement, independent of the RL searcher's final state.
            uuv_ids = ("P22", "P20", "P21")
            uuv_state = self.full_domain.state_from_position_ids(uuv_ids)
            uuv_plot = DecisionSlicePlot(self.full_domain, truth=True)
            saved = uuv_plot.save_uuv_positions_png(
                self.run_dir / "uuv_positions_P22_P20_P21.png", uuv_state
            )
            uuv_plot.deleteLater()
            if not saved:
                self.log_page.append("UUV位置图保存失败，请检查输出目录。")
        except (KeyError, ValueError, OSError) as exc:
            self.log_page.append(f"UUV位置图保存失败：{exc}")
        self.full_experiment_completed = (
            getattr(self, "run_mode", None) == "full"
            and not self.worker.stop_requested.is_set()
        )

    def _show_trajectory(self, boundary):
        self.process_table.setRowCount(0)
        trajectory = boundary.get("trajectory", [])
        observed = self.search_plot.observed
        for step, item in enumerate(trajectory):
            observed[tuple(item["state_index"])] = item["label"]
            self._add_state(self.process_table, "强化学习评价", step, tuple(item["state_index"]))

        if trajectory:
            item = trajectory[-1]
            state = tuple(item["state_index"])
            self.latest_state = state
            self.locate_button.setEnabled(True)
            self.search_plot.set_search_state(state, boundary.get("boundary_pair"))
            self.point_details.show_state(state, item.get("label"), boundary["unique_queried_states"], len(trajectory) - 1)
        for item in (boundary.get("boundary_pair") or {}).values():
            if isinstance(item, dict):
                observed[tuple(item["state_index"])] = item["label"]


    def _load_output_tables(self, run_dir, boundary, filling):
        self.seed_table.setRowCount(0); self.critical_table.setRowCount(0)
        pair = boundary.get("boundary_pair") or {}
        if pair.get("target_side"):
            target = pair["target_side"]
            self._add_state(self.seed_table, "边界初值", boundary["steps"], tuple(target["state_index"]))
        for order, item in enumerate(filling.get("history", []), 1):
            self._add_state(self.process_table, FILL_STAGES.get(item.get("strategy"), "种子填充"), order, tuple(item["state"]))


        path = Path(run_dir) / "critical_scenarios.csv"
        if not path.exists(): return
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream):
                state = tuple(int(record[f"i{i}"]) for i in range(1, 4))
                self._add_state(self.critical_table, "种子填充", record["fill_order"], state)

    def _add_state(self, table, phase, step, state):
        row = table.rowCount()
        table.insertRow(row)
        values = [row+1, phase, step]
        for idx in state:
            pt = self.domain.positions[idx]
            values.extend((pt["point_id"], f"{float(pt['longitude']):.8f}", f"{float(pt['latitude']):.8f}"))
        values.append(self.search_plot.observed[state])
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row, col, item)

    def _select_critical_row(self, row, column):
        if not self.critical_table.item(row, 0): return
        ids = [self.critical_table.item(row, column).text() for column in (3, 6, 9)]
        state = self.domain.state_from_position_ids(ids)
        self._show_state_slice(state)
        self.point_details.show_state(state, self.domain.label(state))

    def _locate_latest(self):
        if self.latest_state is not None:
            self._show_state_slice(self.latest_state)

    def _show_state_slice(self, state):
        for i, combo in enumerate(self.fixed_combos):
            combo.setCurrentIndex(combo.findData(state[i]))
        self.search_plot.set_search_state(state, self.search_plot.boundary_pair)

    def _show_slice_point(self, index, plot):
        state = plot._state_for_index(index)
        labels = self.domain.state_labels if plot.truth else plot.observed
        outcome = {0: "失败", 1: "成功"}.get(labels.get(state), "未调用")
        if state not in self.domain.state_labels:
            outcome = "位置重叠"
        point = dict(self.domain.positions[index], outcome=outcome,
                     source="二维真值切片" if plot.truth else "搜索过程结果")
        if self.point_dialog is not None:
            self.point_dialog.close()
        self.point_dialog = PointDetailsDialog(point, parent=self)
        self.point_dialog.show()
        self.point_dialog.raise_()

    def _on_failed(self, message):
        self.full_experiment_completed = False
        self.save_slice_button.setEnabled(False)
        self.status.setText("运行失败")
        self.log_page.append(f"运行失败：{message}")

    def _release_worker(self):
        self.worker = None
        self.worker_thread = None
        self._update_controls()
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self._update_progress()
        self.stop_button.setEnabled(False)
        self.reset_button.setEnabled(True)
        self.busy_changed.emit()
        self.status_changed.emit(f"场景3 · {self.status.text()}")

