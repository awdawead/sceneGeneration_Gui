"""Independent scenario 2 view. No training or configuration writes."""

import csv
import math
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QAbstractTableModel, QModelIndex, QSignalBlocker, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QImage
from PyQt6.QtWidgets import (
    QWidget,
    QFrame,
    QLabel,
    QHBoxLayout,
    QVBoxLayout,
    QGridLayout,
    QGroupBox,
    QPushButton,
    QLineEdit,
    QTabWidget,
    QTableView,
    QComboBox,
    QSpinBox,
    QProgressBar,
    QFileDialog,
    QMessageBox,
    QAbstractItemView,
    QScrollArea, QToolTip,
    QHeaderView,
)

from app.ui.widgets.visuals import section_heading, tech_icon
from app.ui.widgets.experiment_log import ExperimentLog
from app.services.strict_regions import full_precision, strict_rectangles
from ..domain import CONFIG, FILL, ROOT, CallCounts, Domain, Oracle, read, save
from .grid_plot import BLOCKED, PINK, GridPlot
from .worker import Worker

OUTPUT_DIR = ROOT / "output"
LOG_PATH = ROOT.parent / "logs" / "scene2_experiments.log"

SOURCES = {
    "start": "RL起点",
    "move": "RL局部移动",
    "global": "RL全局探索",
    "refine": "RL边界细化",
    "initial": "初值复验",
    "local": "局部扩展",
}
REASONS = {
    "max_iterations": "达到填充迭代上限",
    "max_no_improvement": "达到连续无新增上限",
    "max_queries": "达到填充调用上限",
    "all_feasible": "已遍历全部可行节点",
}


def pct(a, b):
    return f"{a/b:.2%}" if b else "—"


def source(e):
    if e["stage"] == "fill" and e["source"] == "global":
        return "填充全局采样"
    return SOURCES[e["source"]]


class Rows(QAbstractTableModel):
    def __init__(self, headers):
        super().__init__()
        self.headers = headers
        self.rows = []

    def rowCount(self, parent=QModelIndex()):
        return len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.headers)

    def headerData(self, i, orientation, role):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[i]

    def data(self, index, role):
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role == Qt.ItemDataRole.DisplayRole and index.isValid():
            return str(self.rows[index.row()][index.column()])

    def append(self, rows):
        if rows:
            self.beginInsertRows(QModelIndex(), len(self.rows), len(self.rows) + len(rows) - 1)
            self.rows.extend(rows)
            self.endInsertRows()

    def clear(self):
        self.beginResetModel()
        self.rows = []
        self.endResetModel()


def button(text, slot, icon=None):
    b = QPushButton(text)
    b.clicked.connect(slot)
    if icon:
        b.setIcon(tech_icon(icon))
    b.setMinimumHeight(28)
    return b


def group(layout, title):
    box = QGroupBox(title)
    layout.addWidget(box, 1)
    grid = QGridLayout(box)
    grid.setContentsMargins(2, 2, 2, 2)
    grid.setVerticalSpacing(6)
    grid.setColumnStretch(1, 1)
    return grid


def field(grid, name, widget):
    i = grid.rowCount() if grid.count() else 0
    grid.addWidget(QLabel(name), i, 0)
    grid.addWidget(widget, i, 1)


class ScenarioTwoPage(QWidget):
    changed = pyqtSignal()

    def __init__(self, config=CONFIG, filling=FILL):
        super().__init__()
        self.setObjectName("experimentPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.full_domain = self.d = Domain(config)
        self.defaults = read(filling)
        self.paths = {
            key: str((ROOT / self.d.cfg[key]).resolve())
            for key in ("decision_space_path", "decision_space_config_path", "model_path")
        }
        self.worker = None
        self.trials = []
        self.metrics = {}
        self.settings = {}
        self.model_name = Path(self.paths["model_path"]).name
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        self.status = QLabel("空闲")
        self.tabs = QTabWidget()
        self.tabs.setToolTip("\n".join(self.paths.values()))
        plots = QHBoxLayout()
        layout.addLayout(plots, 1)
        self.truth = GridPlot(self.d, True)
        self.plot = GridPlot(self.d)
        self.progress = QProgressBar()
        self.progress.setFixedHeight(20)
        self.summary = QLabel()
        self.summary.setObjectName("progressText")
        n = len(self.d.valid)
        for plot, title, icon in [
            (self.truth, "真值", "layers"),
            (self.plot, "测试场景优化搜索过程", "chart"),
        ]:
            card = QFrame()
            card.setObjectName("card")
            plots.addWidget(card, 1)
            col = QVBoxLayout(card)
            col.setContentsMargins(14, 8, 14, 9)
            col.setSpacing(5)
            heading = section_heading(title, icon)
            if not plot.truth:
                self.full_header_button = button("运行完整实验", lambda: self.full_button.click())
                self.full_header_button.setObjectName("primary")
                heading.layout().addWidget(self.full_header_button)
            col.addWidget(heading)
            line = QFrame()
            line.setObjectName("processDivider")
            line.setFixedHeight(1)
            col.addWidget(line)
            col.addWidget(plot, 1)
            plot.picked.connect(self.pick)
            footer = QWidget()
            if plot.truth:
                footer.setMinimumHeight(112)
            else:
                footer.setFixedHeight(87)
            col.addWidget(footer)
            foot = QVBoxLayout(footer)
            foot.setContentsMargins(0, 0, 0, 0)
            foot.setSpacing(3)
            legend = "蓝色点：失败场景　粉色点：成功场景　灰色：不可行"
            if plot.truth:
                self.grid_summary, self.class_summary = QLabel(), QLabel()
                self.grid_summary.setVisible(False)
                foot.addWidget(self.grid_summary)
                foot.addWidget(self.class_summary)
                self.recommendation = QLabel()
                self.recommendation.setObjectName("progressText")
                self.recommendation.setWordWrap(True)
                foot.addWidget(self.recommendation)
            else:
                foot.addWidget(self.summary)
                foot.addWidget(self.progress)
                legend = "绿框：智能体起点　白菱形：智能体末点　金环：填充起点"
            text = QLabel(legend)
            text.setObjectName("muted")
            text.setWordWrap(True)
            foot.addWidget(text)
        layout.addWidget(self.tabs)
        self.controls = self.panel("运行控制", "play")
        self.control_panel()
        self.full_header_button.clicked.connect(self.full_button.click)
        self.panel_status()
        self.parameters = self.panel("参数配置", "settings")
        self.parameter_panel()
        self.process = self.table(
            "优化过程数据",
            "chart",
            [
                "评估序号",
                "X",
                "Y",
                "二值结果",
                "行",
                "列",
                "决策/轮次",
                "动作",
                "评估类型",
                "缓存命中",
                "确认种子",
                "耗时(ms)",
                "阶段",
                "关键场景",
            ],
        )
        self.seeds = self.table("已确认种子", "target", ["类型", "X", "Y", "结果", "目标标签"])
        self.targets = self.table(
            "关键场景集合", "layers", ["序号", "X", "Y", "结果", "发现来源", "决策/轮次"]
        )
        self.log_page = ExperimentLog(LOG_PATH)
        self.logs = self.log_page.editor
        self.tabs.addTab(self.log_page, tech_icon("log"), "运行日志")
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.ensurePolished()
        self.tabs.setFixedHeight(
            max(222, *(self.tabs.widget(i).sizeHint().height() for i in range(3)))
            + self.tabs.tabBar().sizeHint().height()
            + 10
        )
        self.initial_values = {key: box.value() for key, box in self.settings.items()}
        self._clear_results()
        self.log_page.append(f'已加载数据 {self.paths["decision_space_path"]}，共 {n} 个场景')
        self.target.currentIndexChanged.connect(self.switch_target)
        for box in self.settings.values():
            box.valueChanged.connect(self.preview)

    def _static_regions(self):
        """Read configured target centers/radii and map them to current grid indices."""
        path = ROOT / "assets/configs/simulation_conversion_config.json"
        if not path.exists():
            return []
        try:
            config = read(path)
            circles = config.get("internal_infeasible_regions", {}).get("circles", [])
            if not circles:
                circles = config.get("infeasible_regions", {}).get("circles", [])
            model_axes = self.d.model_axes
            result = []
            for index, circle in enumerate(circles[:2], 1):
                local = circle.get("center_local_m")
                if local:
                    x_value, y_value = local["east"], local["north"]
                else:
                    x_value = circle.get("local_x_m")
                    y_value = circle.get("local_y_m")
                if x_value is None or y_value is None:
                    continue
                ix = min(range(len(model_axes[0])), key=lambda i: abs(model_axes[0][i] - x_value))
                iy = min(range(len(model_axes[1])), key=lambda i: abs(model_axes[1][i] - y_value))
                result.append(
                    {
                        "state": (ix, iy),
                        "label": f"静态目标{index}",
                        "radius_m": float(circle.get("radius_m", 100.0)),
                        "longitude": self.d.display_axes[0][ix],
                        "latitude": self.d.display_axes[1][iy],
                    }
                )
            return result
        except (OSError, KeyError, TypeError, ValueError):
            return []

    def _result_point_text(self, state):
        lon, lat = (axis[state[i]] for i, axis in enumerate(self.d.display_axes))
        if state not in self.d.mask:
            status = "不可行"
        else:
            status = f"结果 {self.d._labels[state]}"
        return f"经度：{lon:.12g}°　纬度：{lat:.12g}°　状态：{status}"

    def _critical_regions(self):
        target = self.target.currentIndex()
        points = {
            tuple(event["index"])
            for event in self.found.values()
            if event.get("binary_result") == target
        }
        regions = []
        while points:
            seed = points.pop()
            region = {seed}
            stack = [seed]
            while stack:
                i, j = stack.pop()
                for neighbor in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if neighbor in points:
                        points.remove(neighbor)
                        region.add(neighbor)
                        stack.append(neighbor)
            regions.append(region)
        return regions

    def _result_plot(self):
        regions = self._static_regions()
        target = self.target.currentIndex()
        plot = GridPlot(self.d)
        plot.set_physical_aspect(True)
        plot.set_result_legend(
            [
                ("#347fe9", f"关键场景（{target}）"),
                ("#536274", "不可行区域"),
                ("#ffe7a3", "静态目标"),
            ]
        )
        plot.set_static_regions(
            [(r["state"], r["label"], r["radius_m"]) for r in regions]
        )
        plot.set_result_regions(
            [(region, "") for region in self._critical_regions()]
        )
        bait = self._bait_state()
        if bait is not None:
            plot.set_static_targets([(bait, "诱饵")])
        return plot, regions

    def _bait_state(self):
        """Return the nearest grid cell for the fixed bait coordinate."""
        longitude, latitude = 102.85072183, 24.61813306
        axes = self.d.display_axes
        if not axes or not axes[0] or not axes[1]:
            return None
        state = (
            min(range(len(axes[0])), key=lambda i: abs(axes[0][i] - longitude)),
            min(range(len(axes[1])), key=lambda j: abs(axes[1][j] - latitude)),
        )
        if state in self.d.mask:
            return state
        # The fixed bait coordinate may not itself be a sampled grid node.
        # Mark the nearest valid node so the exported task-area image still
        # records the bait location without changing the experiment grid.
        return min(
            self.d.valid,
            key=lambda item: (axes[0][item[0]] - longitude) ** 2
            + (axes[1][item[1]] - latitude) ** 2,
        ) if self.d.valid else None

    def _export_plot_size(self, plot, width=1200):
        """Size an off-screen plot using its physical axis aspect ratio."""
        axes = plot.d.model_axes
        x_span = abs(float(axes[0][-1]) - float(axes[0][0])) if axes[0] else 1.0
        y_span = abs(float(axes[1][-1]) - float(axes[1][0])) if axes[1] else 1.0
        plot_width = max(1, width - 95)
        plot_height = max(300, round(plot_width * y_span / max(x_span, 1e-12)))
        return width, plot_height + 78

    def _save_search_image(self, path):
        """Render the current search layer off-screen without changing the UI."""
        plot = GridPlot(self.d)
        plot.set_physical_aspect(True)
        plot.layer = self.plot.layer.copy()
        plot.path = list(self.plot.path)
        plot.labels = dict(self.plot.labels)
        plot.result_highlights = list(self.plot.result_highlights)
        plot.pair = self.plot.pair
        plot.last = self.plot.last
        plot.origin = self.plot.origin
        plot.show_last = self.plot.show_last
        plot.target = self.plot.target
        plot.recommendation_rectangles = list(self.plot.recommendation_rectangles)
        return self._save_hidden_plot(plot, path)

    def _save_hidden_plot(self, plot, path):
        """Render a hidden widget to an image without opening a native window."""
        try:
            plot.resize(*self._export_plot_size(plot))
            plot.ensurePolished()
            image = QImage(plot.size(), QImage.Format.Format_ARGB32)
            image.fill(QColor("#061a2b"))
            plot.render(image)
            return image.save(str(path))
        finally:
            plot.deleteLater()

    @property
    def busy(self):
        return self.worker is not None

    def jump(self, index):
        self.tabs.setCurrentIndex(index)
        self.scroll_to(self.tabs)

    def scroll_to(self, widget=None):
        parent = self.parentWidget()
        while parent and not isinstance(parent, QScrollArea):
            parent = parent.parentWidget()
        if parent:
            if widget:
                parent.ensureWidgetVisible(widget)
            else:
                parent.verticalScrollBar().setValue(0)

    def panel(self, title, icon):
        card = QFrame()
        card.setObjectName("card")
        outer = QHBoxLayout(card)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        outer.addWidget(content, 1)
        if title in ("运行控制", "参数配置"):
            content.setMaximumWidth(1162)  # two 560 px groups, spacing and margins
            outer.addStretch()
        row = QHBoxLayout(content)
        row.setContentsMargins(14, 9, 14, 10)
        row.setSpacing(14)
        self.tabs.addTab(card, tech_icon(icon), title)
        return row

    def table(self, title, icon, headers):
        dimensions = self.d.info.get("dimensions", [])
        axis_headers = {
            "X": f"{dimensions[0]['display_name']} ({dimensions[0]['unit']})",
            "Y": f"{dimensions[1]['display_name']} ({dimensions[1]['unit']})",
        } if len(dimensions) >= 2 else {"X": "X", "Y": "Y"}
        headers = [axis_headers.get(h, h) for h in headers]
        view = QTableView()
        model = Rows(headers)
        view.setModel(model)
        view.verticalHeader().hide()
        view.setAlternatingRowColors(True)
        view.setTextElideMode(Qt.TextElideMode.ElideNone)
        view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        for i, name in enumerate(headers):
            view.setColumnWidth(
                i,
                (
                    145
                    if name in ("经度 (°)", "纬度 (°)", "X", "Y", "调用来源", "发现来源", "类型")
                    else 90
                ),
            )
        self.tabs.addTab(view, tech_icon(icon), title)
        return model

    def control_panel(self):
        trial = group(self.controls, "单次试验")
        self.inputs = []
        for i, name in enumerate(self.truth.titles):
            entry = QLineEdit(str(self.d.display_axes[i][self.d.valid[0][i]]))
            field(trial, name, entry)
            self.inputs.append(entry)
        self.query_button = button("运行单次试验", self.query)
        trial.addWidget(self.query_button, 2, 0, 1, 2)
        self.trial_result = QLabel("等待调用")
        field(trial, "试验结果", self.trial_result)
        self.trial_count = QLabel("0")
        field(trial, "单次试验调用次数", self.trial_count)
        opt = group(self.controls, "优化试验")
        self.seed_button = button("强化学习初值生成", lambda: self.start("seed"))
        self.fill_button = button("种子填充场景优化", lambda: self.start("fill"))
        self.full_button = button("运行完整试验", lambda: self.start("full"))
        self.full_button.setObjectName("primary")
        for i, b in enumerate((self.seed_button, self.fill_button, self.full_button)):
            opt.addWidget(b, i, 0, 1, 2)
        row = QHBoxLayout()
        self.pause_button = button("暂停", self.pause, "pause")
        self.resume_button = button("继续", self.resume, "play")
        self.stop_button = button("停止", self.stop, "stop")
        self.reset_button = button("重置", self.reset, "reset")
        for b in (self.pause_button, self.resume_button, self.stop_button, self.reset_button):
            row.addWidget(b, 1)
        opt.addLayout(row, 3, 0, 1, 2)
        self.export_button = button("导出试验结果", self.export, "export")
        opt.addWidget(self.export_button, 4, 0, 1, 2)

    def panel_status(self):
        row = self.panel("技术指标", "pulse")
        for title, items in [
            ("真值", ["总场景个数", "成功场景个数", "成功率"]),
            ("搜索结果", ["已发现目标场景个数", "成功率估计结果", "成功率估计误差"]),
            ("试验效率", ["累计调用数字仿真次数", "遍历性场景总个数", "数字试验效率提升"]),
            ("运行概况", ["状态", "数字试验运行次数", "已生成初值个数"]),
        ]:
            grid = group(row, title)
            for name in items:
                label = QLabel()
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.metrics[name] = label
                field(grid, name, label)
        self.metrics["成功率估计误差"].setToolTip(
            "真值成功率与已发现成功率之差的绝对值 ÷ 真值成功率。已发现比例仅为下限。"
        )
        self.metrics["成功率估计结果"].setToolTip(
            "已发现目标场景个数 ÷ 总场景个数。属于当前搜索结果的估计值。"
        )
        self.metrics["数字试验效率提升"].setToolTip("（总场景个数 − 累计调用数字仿真次数）÷ 总场景个数")

    def parameter_panel(self):
        grid = group(self.parameters, "决策变量（°）" if self.d.geographic else "决策变量")
        self.grid_inputs = []
        for dim, (axis, title) in enumerate(zip(self.full_domain.display_axes, self.truth.titles)):
            fields = []
            for col, (suffix, values) in enumerate(
                [("最小值", axis), ("最大值", axis)]
            ):
                box = QComboBox()
                box.setMaxVisibleItems(12)
                box.addItems(
                    [
                        f"{v:.10f}".rstrip("0").rstrip(".") if self.d.geographic else f"{v:.13g}"
                        for v in values
                    ]
                )
                box.setCurrentIndex(len(axis) - 1 if col == 1 else 0)
                box.currentIndexChanged.connect(self.grid_preview)
                fields.append(box)
                row, offset = dim, 2 * col
                grid.addWidget(QLabel(title.split(" (")[0] + suffix), row, offset)
                grid.addWidget(box, row, offset + 1)
            self.grid_inputs.append(fields)
        grid.addWidget(QLabel("网格采样间隔"), 2, 0)
        grid.addWidget(QLabel("5 m"), 2, 1, 1, 3)
        grid.setColumnStretch(3, 1)
        self.grid_info = QLabel()
        self.grid_info.setObjectName("muted")
        self.grid_info.setText("经纬度范围从真实离散网格场景中选择；基础网格物理间隔为5 m。")
        self.grid_info.setWordWrap(True)
        grid.addWidget(self.grid_info, 3, 0, 1, 4)
        self.apply_button = button("应用", self.apply_grid)
        grid.addWidget(self.apply_button, 4, 0, 1, 2)
        self.target = QComboBox()
        self.target.addItems(["结果0", "结果1"])
        label = self.defaults["target_label"]
        if type(label) != int or label not in (0, 1):
            raise ValueError("目标标签必须为 0 或 1")
        self.target.setCurrentIndex(label)
        grid.addWidget(QLabel("目标标签"), 4, 2)
        grid.addWidget(self.target, 4, 3)
        self.preview_label = QLabel()
        self.preview_label.setObjectName("progressText")
        self.parameters.setStretch(0, 1)
        column = QVBoxLayout()
        self.parameters.addLayout(column, 1)
        rl = group(column, "初值生成算法参数")
        fill = group(column, "搜索子算法参数")
        if self.d.cfg["search"]["start_mode"] != "random":
            raise ValueError("场景2仅支持随机起点")
        for panel, key, name in [
            (rl, "seed", "随机种子"),
            (rl, "max_steps", "决策步数上限"),
            (rl, "max_queries", "实际调用预算"),
            (fill, "random_seed", "随机种子"),
            (fill, "max_iterations", "填充迭代上限"),
            (fill, "max_no_improvement", "连续无新增上限"),
            (fill, "local_candidates_per_iteration", "每轮局部候选"),
            (fill, "global_samples_per_iteration", "每轮全局采样"),
            (fill, "max_queries", "填充调用预算"),
        ]:
            value = (self.d.cfg["search"] if panel is rl else self.defaults)[key]
            box = QSpinBox()
            optional = panel is fill and key == "max_queries"
            box.setRange(
                0 if optional or key in ("seed", "random_seed", "max_steps") else 1, 2147483647
            )
            if optional:
                box.setSpecialValueText("不限")
                if value is None:
                    value = 0
                elif value == 0:
                    raise ValueError("填充调用预算须为正整数或 null")
            if type(value) != int or not box.minimum() <= value <= box.maximum():
                raise ValueError(f"{name} 无效：{value}")
            box.setValue(value)
            if key in ("seed", "max_iterations", "max_no_improvement") or (
                key == "max_queries" and not optional
            ):
                field(panel, name, box)
            else:
                box.setParent(self)
                box.hide()
            self.settings["fill_cap" if optional else key] = box
        fill.addWidget(self.preview_label, 2, 0, 1, 2)
        self.grid_preview()

    def selection(self):
        selections = []
        for minimum, maximum in self.grid_inputs:
            low, high = minimum.currentIndex(), maximum.currentIndex()
            if high < low:
                raise ValueError("最大值不能小于最小值")
            selections.append(range(low, high + 1))
        return selections

    def grid_preview(self):
        try:
            indices = self.selection()
            a, b = map(len, indices)
            self.grid_info.setText(
                f"决策网格：{a} × {b} = {a*b} 个场景。"
                "经纬度范围从真实离散网格场景中选择；基础网格物理间隔为5 m。"
            )
        except ValueError as exc:
            self.grid_info.setText(str(exc))

    def applied(self):
        try:
            indices = self.selection()
        except ValueError:
            return False
        return all(
            [axis[i] for i in selection] == current
            for axis, selection, current in zip(self.full_domain.axes, indices, self.d.axes)
        )

    def apply_grid(self):
        if self.busy or self.applied():
            return
        try:
            domain = self.full_domain.subset(self.selection())
        except ValueError as exc:
            QMessageBox.warning(self, "网格无效", str(exc))
            return
        self.d = domain
        for plot in (self.truth, self.plot):
            plot.set_domain(domain)
        self._clear_results()
        self.log_page.append(f"已应用网格，有效节点 {len(domain.valid)}")

    def coordinates(self, event):
        if not self.d.geographic:
            return event["x"], event["y"]
        return tuple(f"{axis[i]:.10f}" for axis, i in zip(self.d.display_axes, event["index"]))

    def configs(self):
        values = {k: b.value() for k, b in self.settings.items()}
        rl = dict(self.d.cfg["search"])
        for key in ("seed", "max_steps", "max_queries"):
            rl[key] = values.pop(key)
        values["max_queries"] = values.pop("fill_cap") or None
        if rl["seed"] != self.d.cfg["search"]["seed"]:
            values["random_seed"] = rl["seed"]
        values["target_label"] = self.target.currentIndex()
        return rl, values

    def fill_limit(self, cfg):
        return min(
            len(self.d.valid),
            cfg["max_queries"] or len(self.d.valid),
            1
            + (cfg["local_candidates_per_iteration"] + cfg["global_samples_per_iteration"])
            * (cfg["max_iterations"] - 1),
        )

    def preview(self):
        rl, cfg = self.configs()
        budget = rl["max_queries"]
        fill = self.fill_limit(cfg)
        self.preview_label.setText(
            f"理论评价预算上限：智能体 {budget} + 填充 {fill} = {budget+fill} 次"
        )
        self.preview_label.setToolTip(
            "填充首轮复验 1 次，后续按局部候选与全局采样合计，受有效节点数及填充调用预算限制。"
        )
        if not self.mode:
            self.limit = budget + fill
            self.refresh()

    def pick(self, p):
        if not self.busy:
            for box, axis, i in zip(self.inputs, self.d.display_axes, p):
                box.setText(str(axis[i]))
            status = "不可行"
            if p in self.d.mask:
                status = f"结果 {self.d._labels[p]}"
            self.trial_result.setText("等待调用" if p in self.d.mask else "当前节点不可行")
            QToolTip.showText(
                QCursor.pos(),
                f"经度：{self.d.display_axes[0][p[0]]:.12g}°\n"
                f"纬度：{self.d.display_axes[1][p[1]]:.12g}°\n状态：{status}",
                self,
            )
            self.jump(0)

    def query(self):
        if self.busy:
            return
        try:
            if not self.applied():
                self.trial_result.setText("请先应用决策网格")
                return

            def index(axis, box):
                value = float(box.text())
                if value in axis:
                    return axis.index(value)
                if self.d.geographic:
                    matches = [i for i, v in enumerate(axis) if value == float(f"{v:.10f}")]
                    if len(matches) == 1:
                        return matches[0]
                raise ValueError("非网格点")

            p = tuple(index(axis, box) for axis, box in zip(self.d.display_axes, self.inputs))
        except ValueError:
            self.trial_result.setText("坐标超出范围或不在网格中")
            return
        if p not in self.d.mask:
            self.trial_result.setText("当前节点不可行")
            return
        label = Oracle(self.d).query(p, "trial")
        self.trials.append(self.d.node(p, label))
        self.trial_result.setText(f"结果 {label}")
        self.trial_count.setText(str(len(self.trials)))
        self.log_page.append(
            f"单次试验 {self.truth.titles[0]}={self.inputs[0].text()}，{self.truth.titles[1]}={self.inputs[1].text()}，结果 {label}"
        )
        self.refresh()
        self.buttons()

    def buttons(self):
        busy = self.busy
        for w in [
            self.tabs.widget(2),
            self.seed_button,
            self.full_button,
            self.full_header_button,
            self.query_button,
            self.reset_button,
            *self.inputs,
        ]:
            w.setEnabled(not busy)
        self.fill_button.setEnabled(not busy and self.boundary is not None)
        self.fill_button.setToolTip("复用当前边界" if self.boundary else "请先生成初始边界")
        self.export_button.setEnabled(not busy and bool(self.rl or self.trials))
        running = busy and not self.worker.stopping
        self.pause_button.setEnabled(running and not self.worker.paused)
        self.resume_button.setEnabled(running and self.worker.paused)
        self.stop_button.setEnabled(running)

    def state(self, text):
        self.status.setText(text)
        self.metrics["状态"].setText(text)
        self.log_page.append(text)
        self.buttons()
        self.changed.emit()

    def reset(self):
        if self.busy:
            return
        for key, box in self.settings.items():
            with QSignalBlocker(box):
                box.setValue(self.initial_values[key])
        with QSignalBlocker(self.target):
            self.target.setCurrentIndex(self.defaults["target_label"])
        for minimum, maximum in self.grid_inputs:
            minimum.setCurrentIndex(0)
            maximum.setCurrentIndex(maximum.count() - 1)
        if self.d is not self.full_domain:
            self.d = self.full_domain
            for plot in (self.truth, self.plot):
                plot.set_domain(self.d)
        self.grid_preview()
        self._clear_results()

    def _recommendation_text(self):
        """Use only this experiment's discovered targets, never truth labels."""
        self.recommendation_rectangles = []
        if not getattr(self, "recommendation_ready", False):
            return "场景布放建议：等待搜索结束后，根据本次搜索结果生成。"
        target = self.target.currentIndex()
        positive = {tuple(event["index"]) for event in self.found.values()
                    if event["binary_result"] == target}
        rectangles = strict_rectangles(positive)
        self.recommendation_rectangles = rectangles
        if not rectangles:
            return "场景布放建议：本次搜索尚未形成全部为关键场景的二维内接矩形。"
        suggestions = ["场景布放建议："]
        for number, rectangle in enumerate(rectangles, 1):
            lon_min = self.d.display_axes[0][rectangle["row_min"]]
            lon_max = self.d.display_axes[0][rectangle["row_max"]]
            lat_min = self.d.display_axes[1][rectangle["col_min"]]
            lat_max = self.d.display_axes[1][rectangle["col_max"]]
            suggestions.append(
                f"{number}. 经度：{full_precision(lon_min)}～{full_precision(lon_max)}°；"
                f"纬度：{full_precision(lat_min)}～{full_precision(lat_max)}°；"
                f"场景数：{rectangle['area']}"
            )
        return "\n".join(suggestions)

    def _update_recommendation(self):
        self.recommendation.setText(self._recommendation_text())
        self.plot.recommendation_rectangles = list(self.recommendation_rectangles)
        self.plot.update()

    def _clear_results(self):
        self.recommendation_ready = False
        info = self.d.info
        n = len(self.d.valid)
        self.grid_summary.setText(
            f"网格 {self.d.shape[0]} × {self.d.shape[1]} = {info['total_nodes']}　·　有效 {n}　·　不可行 {info['infeasible_nodes']}"
        )
        self.class_summary.setText(
            f"失败场景个数：{info['label_0_nodes']}　·　"
            f"成功场景个数：{info['label_1_nodes']}　·　"
            f"成功率：{pct(info['label_1_nodes'], n)}"
        )
        self._update_recommendation()
        self.trials.clear()
        for entry, axis, i in zip(self.inputs, self.d.display_axes, self.d.valid[0]):
            entry.setText(str(axis[i]))
        self.trial_result.setText("等待调用")
        self.trial_count.setText("0")
        self.logs.clear()
        self.mode = None
        self.boundary = None
        self.rl = []
        self.rl_cfg = self.fill_cfg = None
        self.reason = "idle"
        self.limit = 0
        self.rebuild()
        self.preview()
        self.state("空闲")

    def rebuild(self):
        self.recommendation_ready = False
        self.counts = CallCounts()
        self.fills = []
        self.found = {}
        self.regions = 0
        self.process.clear()
        self.targets.clear()
        self.plot.clear()
        self.push(self.rl)
        self.mark()
        self._update_recommendation()

    def mark(self):
        self.seeds.clear()
        t = self.target.currentIndex()
        pair = None
        if self.boundary:
            a, b = [self.boundary[k] for k in ("boundary_zero", "boundary_one")]
            pair = [tuple(e["index"]) for e in (a, b)]
            self.seeds.append(
                [
                    (name, *self.coordinates(e), e["binary_result"], t)
                    for name, e in [("0侧边界", a), ("1侧边界", b), ("当前种子", (a, b)[t])]
                ]
            )
        for plot in (self.truth, self.plot):
            plot.pair = pair
            plot.target = t
            plot.update()

    def switch_target(self):
        if self.busy:
            return
        if self.boundary:
            self.mode = "seed"
            self.limit = self.rl_cfg["max_queries"]
            self.fill_cfg = None
            self.reason = "boundary_found"
            self.state("边界已就绪")
        self.rebuild()
        self.log_page.append(f"目标切换至结果 {self.target.currentIndex()}，按当前智能体记录更新集合")
        self.preview()

    def start(self, mode):
        if self.busy:
            return
        if not self.applied():
            QMessageBox.information(self, "参数尚未应用", "请先应用决策网格")
            return
        if mode == "fill" and not self.boundary:
            self.log_page.append("请先生成初始边界")
            return
        rl, cfg = self.configs()
        if mode != "fill":
            self.rl_cfg = rl
            self.rl = []
            self.boundary = None
        self.fill_cfg = None if mode == "seed" else cfg
        self.mode = mode
        self.limit = self.rl_cfg["max_queries"] + (self.fill_limit(cfg) if self.fill_cfg else 0)
        self.reason = "running"
        self.rebuild()
        self.worker = Worker(
            domain=self.d,
            search_settings=self.rl_cfg,
            filling=cfg,
            boundary=self.boundary,
            seed_only=mode == "seed",
        )
        self.worker.update_ready.connect(self.on_event)
        self.worker.finished.connect(self.finished)
        self.phase = "复用已确认边界" if mode == "fill" else "智能体搜索中"
        self.log_page.append(f"目标标签 {cfg['target_label']} · 本次理论评价预算上限 {self.limit}")
        self.state(self.phase)
        self.scroll_to()
        self.worker.start()

    def on_event(self, kind, data):
        if kind == "queries":
            (self.rl if data[0]["stage"] == "rl" else self.fills).extend(data)
            self.push(data)
        elif kind == "loaded":
            self.log_page.append("已加载模型 " + self.paths["model_path"])
        elif kind == "boundary":
            if data["success"]:
                self.boundary = data
                self.log_page.append(f"已找到有效01边界，智能体调用 {data['actual_queries']} 次")
                self.mark()
        elif kind == "filling":
            self.phase = "种子填充中"
            if not self.worker.paused and not self.worker.stopping:
                self.state(self.phase)

    def push(self, events):
        t = self.target.currentIndex()
        rows, targets = [], []
        for e in events:
            i = len(self.process.rows) + len(rows) + 1
            v = e["binary_result"]
            hit = v == t
            stage = "强化学习初值生成" if e["stage"] == "rl" else "种子填充场景优化"
            self.counts.add(e, e["stage"] == "rl")
            rows.append(
                (
                    i,
                    *self.coordinates(e),
                    v,
                    e["index"][0], e["index"][1], e["round"],
                    e.get("action", "—"), source(e), "否", "—", "—", stage,
                    "是" if hit else "否",
                )
            )
            p = tuple(e["index"])
            if hit and p not in self.found:
                if (
                    e["stage"] == "fill"
                    and e["source"] == "global"
                    and not any(q in self.found for q in self.d.graph[p])
                ):
                    self.regions += 1
                    if self.regions == 1:
                        self.log_page.append("全局采样发现与已知目标不相邻的新目标点")
                self.found[p] = e
                targets.append((len(self.found), *self.coordinates(e), v, source(e), e["round"]))
        self.process.append(rows)
        self.targets.append(targets)
        self.plot.add(events, t)
        self.refresh()

    def refresh(self):
        n = len(self.d.valid)
        t = self.target.currentIndex()
        info = self.d.info
        total = info[f"label_{t}_nodes"]
        a, b = len(self.rl), len(self.fills)
        calls = len(self.counts.nodes)
        new_fill = calls - self.counts.rl
        found = len(self.found)
        usage = pct(calls, self.limit)
        self.summary.setText(
            f"累计调用数字仿真次数：{calls} 次　·　智能体 {self.counts.rl} 次 + 种子填充 {new_fill} 次　·　"
            f"目标结果 {t}　·　已发现 {found} / {total}（{pct(found,total)}）"
        )
        self.progress.setRange(0, 10000)
        self.progress.setValue(round(10000 * calls / self.limit) if self.limit else 0)
        self.progress.setFormat(
            f"累计调用数字仿真次数 / 理论调用预算上限　{calls} / {self.limit} 次（{usage}）"
        )
        self.progress.setToolTip(
            "累计调用按两阶段唯一节点统计，预算为两阶段评价上限之和。智能体按实际调用预算，填充首轮 1 次，后续每轮最多局部候选＋全局采样，受可行数和额外预算限制。单次试验另计。"
        )
        self.stats = {
            "总场景个数": info["total_nodes"],
            "成功场景个数": info["label_1_nodes"],
            "成功率": pct(info["label_1_nodes"], n),
            "不可行节点数": info["infeasible_nodes"],
            "结果0": info["label_0_nodes"],
            "结果1": info["label_1_nodes"],
            "目标标签": t,
            "目标真值数量": total,
            "已发现目标数量": found,
            "目标覆盖率": pct(found, total),
            "已发现目标场景个数": found,
            "成功率估计结果": pct(found, n),
            # Keep the machine-readable field for existing exports/tests.
            "已发现目标场景比例": pct(found, n),
            "智能体实际调用": a,
            "填充实际调用": new_fill,
            "填充阶段评价次数": b,
            "累计调用数字仿真次数": calls,
            "累计实际调用": calls,
            "理论调用上限": self.limit,
            "调用预算使用率": usage,
            "当前模型": self.model_name,
            "起点模式": "随机可行点",
            "目标真值比例": pct(total, n),
            "数字试验效率提升": pct(n - calls, n),
        }
        self.stats.update(
            {
                "遍历性场景总个数": n,
                "已发现目标场景个数": found,
                "成功率估计误差": pct(abs(total - found), total),
                "数字试验运行次数": calls,
                "已生成初值个数": int(self.boundary is not None),
            }
        )
        for name, label in self.metrics.items():
            if name != "状态":
                label.setText(str(self.stats[name]))

    def pause(self):
        if self.busy:
            self.worker.control(paused=True)
            self.state("已暂停")

    def resume(self):
        if self.busy:
            self.worker.control()
            self.log_page.append("用户继续")
            self.state(self.phase)

    def stop(self):
        if self.busy:
            self.worker.control(stop=True)
            self.state("正在停止")

    def finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        self.plot.show_last = False
        self.plot.update()
        if not self.counts.nodes.issubset(self.d.mask):
            self.log_page.append("警告：调用统计包含无效节点，请检查当前取值域及索引。")
        completed_full_run = self.mode == "full" and not worker.error and not worker.stopping
        if worker.error:
            self.reason = "error"
            self.log_page.append(worker.error)
            self.state("运行异常")
        elif worker.stopping:
            self.reason = "stopped"
            self.state("已停止")
        elif not self.boundary:
            self.reason = "no_boundary"
            self.state("未找到有效01边界")
        elif self.mode == "seed":
            self.reason = "boundary_found"
            self.state("边界已就绪")
        else:
            self.reason = worker.result["filling"]["termination"]
            self.log_page.append(REASONS[self.reason])
            if self.regions:
                self.log_page.append(f"全局采样发现 {self.regions} 个与当时已知目标不相邻的新目标点")
            self.state("已完成")
        self.recommendation_ready = (
            self.mode in ("full", "fill") and not worker.error
            and not worker.stopping and self.boundary is not None
        )
        self._update_recommendation()
        if completed_full_run:
            try:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                self.export_to(OUTPUT_DIR, automatic=True)
            except (OSError, ValueError) as exc:
                self.log_page.append(f"自动保存失败：{exc}")
                QMessageBox.warning(self, "自动保存失败", f"{exc}\n结果仍在，请手动导出。")

    def export_to(self, folder, automatic=False):
        dest = Path(folder) / datetime.now().strftime("scenario_02_%Y%m%d_%H%M%S_%f")
        dest.mkdir()
        save(
            dest / "result.json",
            dict(
                scenario_id=2,
                paths=self.paths,
                data_sha256=self.full_domain.sha,
                display_axes=self.d.display_axes,
                axis_titles=self.truth.titles,
                mode=self.mode,
                status=self.status.text(),
                termination=self.reason,
                search=self.rl_cfg,
                filling=self.fill_cfg,
                target_label=self.target.currentIndex(),
                boundary=self.boundary,
                rl_path=self.rl,
                rl_calls=len(self.rl),
                fill_history=self.fills,
                fill_calls=len(self.fills),
                targets=list(self.found.values()),
                single_trials=self.trials,
                **self.counts.summary(len(self.d.valid)),
                theoretical_limit=self.limit,
                metrics=self.stats,
                grid=self.d.info,
            ),
        )
        for name, model in [
            ("process", self.process),
            ("critical_scenes", self.targets),
            ("seeds", self.seeds),
        ]:
            with (dest / (name + ".csv")).open("x", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(model.headers)
                writer.writerows(model.rows)
        if not self._save_search_image(dest / "search.png"):
            raise OSError("保存搜索图失败")
        if not automatic and not self._save_result_preview_image(
            dest / "scenario_02_search_result.png"
        ):
            raise OSError("保存关键场景图失败")
        if not automatic and not self._save_result_preview_image(dest / "scenario_02_bait.png"):
            raise OSError("保存诱饵任务区域图失败")
        if not self._save_key_scene_validation_image(
            dest / "critical_scenes_only_bait.png"
        ):
            raise OSError("保存关键场景诱饵验证图失败")
        self.log_page.append(("已自动保存 " if automatic else "已导出结果 ") + str(dest))
        return dest

    def _save_result_preview_image(self, path):
        plot, _ = self._result_plot()
        return self._save_hidden_plot(plot, path)

    def _save_key_scene_validation_image(self, path):
        from types import SimpleNamespace
        from app.services.export_service import _export_key_scene_validation_image

        # Export only actual discoveries from this experiment, never truth labels.
        states = {tuple(event["index"]) for event in self.found.values()
                  if event.get("binary_result") == 0}
        axes = self.d.display_axes
        points = [SimpleNamespace(a=axes[0][i], b=axes[1][j])
                  for i, j in sorted(states)]
        from ..data_conversion.simulation_grid import local_to_lon_lat
        config = read(ROOT / "assets/configs/simulation_conversion_config.json")
        origin = config.get("decision_space", {})
        circles = config.get("internal_infeasible_regions", {}).get("circles", [])
        target_regions = []
        for index, circle in enumerate(circles[:2], 1):
            local = circle.get("center_local_m", {})
            longitude, latitude = local_to_lon_lat(
                local.get("east", circle.get("local_x_m")),
                local.get("north", circle.get("local_y_m")),
                origin["center_lon"], origin["center_lat"],
            )
            target_regions.append(dict(longitude=longitude, latitude=latitude,
                                       radius_m=float(circle["radius_m"]),
                                       label=f"静态目标{index}"))
        _export_key_scene_validation_image(
            Path(path), points,
            (axes[0][0], axes[0][-1], axes[1][0], axes[1][-1]),
            [(102.85072183, 24.61813306, "实际渔网布放位置：102.85072183°，24.61813306°")],
            geographic=True,
            target_regions=target_regions,
        )
        return True

    def export(self):
        folder = QFileDialog.getExistingDirectory(self, "选择场景2导出目录")
        if folder:
            try:
                self.export_to(folder)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "导出失败", str(exc))
