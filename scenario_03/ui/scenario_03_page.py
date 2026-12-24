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
    QTableWidgetItem, QTextEdit, QVBoxLayout, QWidget,
    QGroupBox, QProgressBar, QFileDialog, QHeaderView,
)

from app.ui.widgets.visuals import section_heading, tech_icon, StatusDecoration
from ..domain import CONFIG, ROOT, SEARCH_CONFIG, ScenarioThreeDomain
from ..rl_boundary.search_boundary import search
from ..seed_filling.search import fill, write_outputs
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

    def run(self):
        try:
            space_config_path = self.config["space_config"]
            data_path = self.config["data_path"]
            domain = ScenarioThreeDomain(space_config_path, decision_space_path=data_path)
            output_root = ROOT / "outputs"
            output_root.mkdir(parents=True, exist_ok=True)
            run_dir = output_root / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
            run_dir.mkdir(parents=True, exist_ok=False)
            effective = {
                "target_label": self.target_label,
                "seed": self.seed,
                "max_steps": self.max_steps,
                "filling_max_queries": self.filling_budget,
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
                target_label=self.target_label,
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
                    max_queries=self.filling_budget, max_iterations=self.max_steps * 10,
                    boundary=boundary, seed_id="boundary_target_seed",
                )
                write_outputs(filling, domain, run_dir / "filling", boundary_path=boundary_path)
                source_csv = run_dir / "filling" / "critical_scenarios.csv"
                source_report = run_dir / "filling" / "seed_filling_report.json"
                (run_dir / "critical_scenarios.csv").write_bytes(source_csv.read_bytes())
                (run_dir / "seed_filling_report.json").write_bytes(source_report.read_bytes())
            else:
                filling = {"target_label": self.target_label, "seed_count": len(seeds),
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
        self.search_config_path = SEARCH_CONFIG
        self.search_config = _read_json(self.search_config_path)
        self.space_config_path = _resolve(self.root, self.search_config["decision_space_config_path"])
        self.data_path = _resolve(self.root, self.search_config["decision_space_path"])
        self.model_path = _resolve(self.root, self.search_config["model_path"])
        self.filling_config_path = self.root / "assets" / "configs" / "seed_filling_config.json"
        self.domain = ScenarioThreeDomain(self.space_config_path, decision_space_path=self.data_path)
        self.worker = None
        self.worker_thread = None
        self.poll = QTimer(self)
        self.poll.setInterval(40)
        self.poll.timeout.connect(self._run_worker)
        self.run_dir = None
        self.point_dialog = None
        self.visual_searcher = 2
        self.visual_state = [0, 1, 2]
        self._build_ui()
        self._reset_view()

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
            grid.addWidget(QLabel(f"搜索体{i+1}"), i, 0)
            grid.addWidget(box, i, 1, 1, 2)
            self.single_boxes.append(box)
        trial = QPushButton("运行单次试验")
        trial.clicked.connect(self._trial)
        self.trial_result = QLabel("结果：—")
        grid.addWidget(trial, 3, 0, 1, 2)
        grid.addWidget(self.trial_result, 3, 2)
        run_group = QGroupBox("优化试验")
        run_buttons = QVBoxLayout(run_group)
        control_layout.addWidget(single, 4)
        control_layout.addWidget(run_group, 4)
        control_layout.addStretch(2)
        parameters = QFrame(); parameters.setObjectName("card")
        parameter_layout = QHBoxLayout(parameters)
        variables = QGroupBox("决策变量")
        var_grid = QGridLayout(variables)
        for j, title in enumerate(("变量", "最小值", "最大值", "取值方式")):
            var_grid.addWidget(QLabel(title), 0, j)
        for j, (axis, key) in enumerate((("经度", "longitude"), ("纬度", "latitude"))):
            values = [float(pt[key]) for pt in self.domain.positions]
            for i in range(3):
                for col, value in enumerate((f"搜索体{i+1}{axis}(°)", f"{min(values):.8f}", f"{max(values):.8f}", "按位置编号配对")):
                    var_grid.addWidget(QLabel(value), 2*i+j+1, col)
        parameter_group = QGroupBox("算法参数与取值域")
        fields = QGridLayout(parameter_group)
        parameter_layout.addWidget(variables, 3)
        parameter_layout.addWidget(parameter_group, 2)
        self.total = len(self.domain.state_labels)
        self.ones = sum(self.domain.state_labels.values())
        n = len(self.position_names)
        fields.addWidget(QLabel(f"理论合法：{n} × {n-1} × {n-2} = {n*(n-1)*(n-2):,} · 可搜索：{self.total:,}"), 0, 0, 1, 4)
        self.limit_hint = QLabel()
        fields.addWidget(self.limit_hint, 3, 0, 1, 4)

        self.target_combo = QComboBox(); self.target_combo.addItems(["0", "1"])
        self.target_combo.setCurrentText(str(self.search_config.get("target_label", 0)))
        self.seed_spin = QSpinBox(); self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(int(self.search_config.get("seed", 40)))
        self.steps_spin = QSpinBox(); self.steps_spin.setRange(1, 100000)
        self.steps_spin.setValue(int(self.search_config.get("max_steps", 200)))
        filling = _read_json(self.filling_config_path)
        self.budget_spin = QSpinBox(); self.budget_spin.setRange(1, 1000000)
        self.budget_spin.setValue(int(filling.get("max_queries", 100)))
        self.inputs = (self.target_combo, self.seed_spin, self.steps_spin, self.budget_spin)
        for i, (label, widget) in enumerate(zip(
            ("关键场景目标", "随机种子", "决策步数上限", "填充调用上限"), self.inputs
        )):
            row, column = divmod(i, 2)
            fields.addWidget(QLabel(label), row + 1, column * 2)
            fields.addWidget(widget, row + 1, column * 2 + 1)
        self.target_combo.currentTextChanged.connect(self._update_progress)
        self.steps_spin.valueChanged.connect(self._update_progress)
        self.budget_spin.valueChanged.connect(self._update_progress)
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
        for widget in self.inputs[:3]:
            signal = widget.currentIndexChanged if widget is self.target_combo else widget.valueChanged
            signal.connect(self._invalidate_seed)

        plots = QHBoxLayout(); plots.setSpacing(8)
        truth_card = QFrame(); truth_card.setObjectName("card")
        truth_layout = QVBoxLayout(truth_card)
        truth_layout.addWidget(section_heading("真值", "layers"))
        self.truth_plot = DecisionSlicePlot(self.domain, truth=True)
        self.truth_plot.point_clicked.connect(lambda index: self._show_slice_point(index, "真值切片"))
        truth_layout.addWidget(self.truth_plot, 1)
        truth_hint = QLabel("蓝点：结果 0 · 粉点：结果 1 · 灰点：位置重叠 · 棕点：缺测")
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
        heading = section_heading("测试场景优化搜索过程", "chart")
        self.locate_button = QPushButton("定位最近搜索切片")
        self.locate_button.clicked.connect(self._locate_latest)
        heading.layout().addWidget(self.locate_button)
        search_layout.addWidget(heading)
        self.search_plot = DecisionSlicePlot(self.domain)
        self.search_plot.point_clicked.connect(lambda index: self._show_slice_point(index, "搜索过程切片"))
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
        legend = QLabel("粉点：1 · 蓝点：0 · 深灰：未调用 · 浅灰：不可行 · 棕点：缺测 · 青环：选中点 · 白环：边界邻点 · 金环：填充起点")
        legend.setObjectName("muted")
        for widget in (self.progress_text, self.progress, legend):
            footer.addWidget(widget)
        search_layout.addWidget(search_footer)
        for widget in (self.truth_footer, search_footer):
            widget.setFixedHeight(max(self.truth_footer.sizeHint().height(), search_footer.sizeHint().height()))
        self.point_details = PointDetails(self.domain)
        plots.addWidget(search_card, 1)
        layout.addLayout(plots, 1)

        self.logs = QTextEdit(); self.logs.setReadOnly(True)

        self.tabs = QTabWidget()
        status_card = QFrame(); status_card.setObjectName("card")
        status_layout = QHBoxLayout(status_card)
        self.metrics = []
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
                grid.addWidget(QLabel(name), i, 0)
                grid.addWidget(value, i, 1, Qt.AlignmentFlag.AlignRight)
                self.metrics.append(value)
            status_layout.addWidget(group, 4)
        status_layout.addWidget(StatusDecoration(), 1)
        headers = ["序号", "阶段", "步数/序次"]
        for i in range(1, 4):
            headers.extend([f"搜索体{i}", f"经度{i}(°)", f"纬度{i}(°)"])
        headers.append("结果")
        self.process_table = self._table(headers)
        self.seed_table = self._table(headers)
        self.critical_table = self._table(headers)

        self.critical_table.cellClicked.connect(self._select_critical_row)
        self.visual_settings = self._visual_settings_panel()
        for page, icon, title in (
            (controls, "play", "运行控制"), (status_card, "pulse", "运行状态"),
            (parameters, "settings", "参数配置"), (self.visual_settings, "layers", "可视化设置"),
            (self.process_table, "chart", "优化过程数据"), (self.seed_table, "target", "已确认种子"),
            (self.critical_table, "layers", "关键场景集合"), (self.logs, "log", "运行日志"),
        ):
            self.tabs.addTab(page, tech_icon(icon), title)
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.setFixedHeight(max(265, max(self.tabs.widget(i).sizeHint().height() for i in range(4)) + self.tabs.tabBar().sizeHint().height() + 8))
        layout.addWidget(self.tabs)

    def _visual_settings_panel(self):
        panel = QFrame(); panel.setObjectName("card")
        layout = QHBoxLayout(panel)
        display = QGroupBox("显示维度")
        fixed = QGroupBox("固定维度 · 仅改变显示，不影响搜索")
        layout.addWidget(display, 4)
        layout.addWidget(fixed, 6)
        layout.addStretch(2)
        form = QGridLayout(display)
        positions = QGridLayout(fixed)
        form.addWidget(QLabel("X 轴"), 1, 0)
        form.addWidget(QLabel("初始经度 (°)"), 1, 1)
        form.addWidget(QLabel("Y 轴"), 2, 0)
        form.addWidget(QLabel("初始纬度 (°)"), 2, 1)


        form.addWidget(QLabel("显示搜索体"), 0, 0)
        self.display_combo = QComboBox()
        self.display_combo.addItems(["搜索体1", "搜索体2", "搜索体3"])
        self.display_combo.setCurrentIndex(self.visual_searcher)
        self.display_combo.currentIndexChanged.connect(self._visual_changed)
        form.addWidget(self.display_combo, 0, 1)
        self.fixed_combos = []
        for index in range(3):
            positions.addWidget(QLabel(f"搜索体{index + 1} 固定位置"), index + 1, 0)
            combo = QComboBox()
            combo.addItems(self.position_names)
            combo.setCurrentIndex(self.visual_state[index])
            combo.currentIndexChanged.connect(lambda value, index=index: self._fixed_changed(index, value))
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
        self.run_dir = None
        self._invalidate_seed()
        self.export_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.boundary_calls = self.filling_calls = 0
        self.status.setText("空闲")
        self.summary.setText("等待开始优化")
        self.logs.clear()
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

    def _fixed_changed(self, index, value):
        self.visual_state[index] = int(value)
        self._refresh_slice()

    def _refresh_slice(self):
        if not hasattr(self, "truth_plot"):
            return
        state = tuple(self.visual_state)
        self.truth_plot.set_slice(self.visual_searcher, state)
        self.search_plot.set_slice(self.visual_searcher, state)
        fixed = [
            f"搜索体{i + 1}：{self.position_names[value]}"
            for i, value in enumerate(state) if i != self.visual_searcher
        ]
        self.fixed_summary.setText(" · ".join(
            f"搜索体{i+1} {pt['point_id']} ({float(pt['longitude']):.6f}°, {float(pt['latitude']):.6f}°)"
            for i, idx in enumerate(state) if i != self.visual_searcher
            for pt in [self.domain.positions[idx]]
        ))
        self.fixed_summary.setToolTip("\n".join(fixed))
        labels = [self.domain.state_labels.get(self.truth_plot._state_for_index(i))
                  for i in range(len(self.domain.positions))]
        zeros, ones = labels.count(0), labels.count(1)
        ratio = f"{ones / (zeros + ones):.2%}" if zeros + ones else "—"
        self.truth_summary.setText(
            f"切片 {len(labels)} 点 · 结果 0：{zeros} · 结果 1：{ones} · 结果 1 占比：{ratio}"
        )
        self._update_progress()

    def _update_progress(self):
        if not hasattr(self, "progress"):
            return
        boundary_calls = getattr(self, "boundary_calls", 0)
        filling_calls = getattr(self, "filling_calls", 0)
        target = self.target_label if self.busy or self.run_dir else self.target_combo.currentText()
        in_slice = sum(self.search_plot.in_slice(state) for state in self.search_plot.observed)
        calls = boundary_calls + filling_calls
        self.progress_text.setText(
            f"累计调用：{calls} 次 · 智能体 {boundary_calls} + 填充 {filling_calls}"
            f" · 目标 {target} · 当前切片 {in_slice} 点"
        )
        limit = getattr(self, "run_limit", 0) if self.busy or self.run_dir else 0
        limit = limit or self.steps_spin.value() + 1 + self.budget_spin.value()
        found = sum(self.search_plot.observed.values())
        n = self.total
        values = (n, self.ones, f"{self.ones/n:.2%}", found, f"{found/n:.2%}",
                  f"{abs(self.ones-found)/self.ones:.2%}" if self.ones else "—",
                  calls, n, f"{1-calls/n:.2%}", None, calls, self.seed_table.rowCount())
        for widget, value in zip(self.metrics, values):
            if value is not None:
                widget.setText(str(value))
        self.limit_hint.setText(f"完整试验上限：智能体 {self.steps_spin.value()+1} + 填充 {self.budget_spin.value()} = {self.steps_spin.value()+1+self.budget_spin.value()} 次")
        self.progress.setRange(0, limit)
        self.progress.setValue(min(calls, limit))
        if self.busy and not self.run_dir:
            self.progress.setFormat("正在运行边界搜索与种子填充…")
        else:
            self.progress.setFormat(f"累计调用 / 预设调用上限  {calls} / {limit} 次  ({calls / limit:.2%})")
        self.progress.setToolTip("智能体最多记录决策步数上限 + 1 个状态，再加填充调用预算。")

    @property
    def busy(self):
        return self.worker is not None

    def _trial(self):
        state = tuple(box.currentIndex() for box in self.single_boxes)
        result = self.domain.state_labels.get(state, "缺测" if self.domain.is_valid_state(state) else "位置重叠")
        self.trial_result.setText(f"结果：{result}")
        if state in self.domain.state_labels:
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
                self.logs.append(f"已导出至 {dest}")
            except (OSError, ValueError) as exc:
                self.logs.append(f"导出失败：{exc}")
            self.tabs.setCurrentWidget(self.logs)

    def start(self, mode="full"):
        if self.busy:
            return
        previous = self.cached_boundary if mode == "fill" else None
        if mode == "fill" and not previous:
            return
        self._reset_view()
        self.seed_button.setEnabled(False)
        self.logs.append("开始种子填充" if previous else "开始强化学习初值生成")
        self.pause_button.setEnabled(True)
        self.target_label = int(self.target_combo.currentText())
        self.run_limit = self.steps_spin.value() + 1 + self.budget_spin.value()
        self.worker = ScenarioThreeWorker(
            config={"search_config": self.search_config_path, "space_config": self.space_config_path,
                    "boundary": previous, "seed_only": mode == "seed",
                    "data_path": self.data_path, "model_path": self.model_path},
            target_label=self.target_label, seed=self.seed_spin.value(),
            max_steps=self.steps_spin.value(), filling_budget=self.budget_spin.value(),
        )
        self.status.setText("运行中")
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.reset_button.setEnabled(False)
        for widget in self.inputs:
            widget.setEnabled(False)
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
            box.setCurrentIndex(i)
            self.fixed_combos[i].setCurrentIndex(i)
        self.display_combo.setCurrentIndex(2)
        self.trial_result.setText("结果：—")
        self._reset_view()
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
            f"Seed数量：{filling.get('seed_count', 0)} · "
            f"关键场景：{filling.get('critical_scene_count', 0)} · "
            f"查询次数：{filling.get('new_query_count', 0)} · "
            f"达到预算：{'是' if filling.get('budget_reached') else '否'}"
        )
        self.logs.append(f"输出目录：{self.run_dir}")
        self._load_output_tables(self.run_dir, boundary, filling)
        self.logs.append(self.summary.text())
        if self.seed_table.rowCount():
            self.cached_boundary = boundary
        self.export_button.setEnabled(True)
        self._update_progress()
        self.search_plot.update()
        if not self.search_plot.save_png(self.run_dir / "scenario_03_result.png"):
            self.logs.append("结果图保存失败，请检查输出目录。")

    def _show_trajectory(self, boundary):
        self.process_table.setRowCount(0)
        trajectory = boundary.get("trajectory", [])
        observed = self.search_plot.observed
        for step, item in enumerate(trajectory):
            observed[tuple(item["state_index"])] = item["label"]
            self._add_state(self.process_table, "智能体", step, tuple(item["state_index"]))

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
            self._add_state(self.seed_table, "智能体", boundary["steps"], tuple(target["state_index"]))
        for order, item in enumerate(filling.get("history", []), 1):
            self._add_state(self.process_table, "种子填充", order, tuple(item["state"]))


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
            combo.setCurrentIndex(state[i])
        self.search_plot.set_search_state(state, self.search_plot.boundary_pair)

    def _show_slice_point(self, index, source):
        point = self.domain.positions[index]
        state = list(self.visual_state)
        state[self.visual_searcher] = index
        valid = self.domain.is_valid_state(state) and tuple(state) in self.domain._valid_set
        point = dict(point, source=source + (" · 当前固定组合可用" if valid else " · 当前固定组合不可用"))
        if self.point_dialog is not None:
            self.point_dialog.close()
        self.point_dialog = PointDetailsDialog(point, parent=self)
        self.point_dialog.show()
        self.point_dialog.raise_()

    def _on_failed(self, message):
        self.status.setText("异常")
        self.logs.append(f"运行失败：{message}")

    def _release_worker(self):
        self.worker = None
        self.worker_thread = None
        self.start_button.setEnabled(True)
        self.seed_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.resume_button.setEnabled(False)
        self.fill_button.setEnabled(self.cached_boundary is not None)
        self._update_progress()
        self.stop_button.setEnabled(False)
        self.reset_button.setEnabled(True)
        for widget in self.inputs:
            widget.setEnabled(True)
        self.busy_changed.emit()
        self.status_changed.emit(f"场景3 · {self.status.text()}")

