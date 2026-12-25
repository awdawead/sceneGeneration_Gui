"""Live process panel with independent progress."""

from PyQt6.QtCore import QSize
from PyQt6.QtWidgets import QFrame, QLabel, QProgressBar, QHBoxLayout, QPushButton, QVBoxLayout

from .plot_canvas import PlotCanvas
from .visuals import tech_icon
from app.services.scenario_labels import variable_label
from app.services.strict_regions import full_precision, strict_rectangles


class ProcessView(QFrame):
    def __init__(self, title, trajectory=False):
        super().__init__()
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 7, 14, 7)
        layout.setSpacing(4)
        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        mark = QLabel()
        mark.setPixmap(tech_icon("flask" if trajectory else "layers").pixmap(QSize(24, 24)))
        heading = QLabel(title)
        heading.setObjectName("sectionTitle")
        title_row.addWidget(mark)
        title_row.addWidget(heading, 1)
        if trajectory:
            self.full_button = QPushButton("运行完整实验")
            self.full_button.setObjectName("primary")
            title_row.addWidget(self.full_button)
        layout.addLayout(title_row)
        divider = QFrame()
        divider.setObjectName("processDivider")
        divider.setFixedHeight(1)
        layout.addWidget(divider)
        self.canvas = PlotCanvas("", kind="trajectory" if trajectory else "truth")
        self.canvas.setFixedHeight(420)
        layout.addWidget(self.canvas, 1)
        self.summary = QLabel()
        self.summary.setObjectName("progressText")
        layout.addWidget(self.summary)
        if trajectory:
            self.summary.setFixedHeight(18)
            self.run_limits = None
            self.progress = QProgressBar()
            self.progress.setFixedHeight(20)
            layout.addWidget(self.progress)
            legend = ("青实线：策略调用　橙虚线：全局跳转　紫点线：边界细化　箭头：调用方向\n"
                      "绿框：智能体起点　白菱形：智能体末点　金环：填充起点　蓝色点：失败场景　粉色点：成功场景（关键场景）")
        else:
            self.summary.setVisible(False)
            self.distribution = QLabel()
            self.distribution.setObjectName("progressText")
            layout.addWidget(self.distribution)
            legend = "蓝色点：失败场景 · 粉色点：成功场景（关键场景）"
        self.legend = QLabel(legend)
        self.legend.setWordWrap(True)
        self.legend.setObjectName("muted" if trajectory else "progressText")
        if not trajectory:
            for label in (self.summary, self.distribution, self.legend):
                label.setFixedHeight(24)
        else:
            self.legend.setMinimumHeight(34)
        layout.addWidget(self.legend)
        self.recommendation = QLabel()
        self.recommendation.setObjectName("progressText")
        self.recommendation.setWordWrap(True)
        self.recommendation.setMinimumHeight(42)
        self.recommendation.setVisible(not trajectory)
        self.recommendation_rectangles = []
        layout.addWidget(self.recommendation)

    def set_truth(self, dataset, grid):
        layers = ([], [])
        for a, b in grid.points:
            value = dataset.values.get((round(a, 10), round(b, 10)))
            if value is not None:
                layers[value].append((a, b))
        self.canvas.set_truth_layers(layers)
        zeros, ones = map(len, layers)
        self.truth_counts = zeros, ones
        missing = len(grid.points) - zeros - ones
        self.summary.setText(f"网格：{grid.shape[0]} × {grid.shape[1]}   ·   共 {len(grid.points)} 个场景")
        ratio = f"{ones / (zeros + ones):.2%}" if zeros + ones else "—"
        self.distribution.setText(f"失败场景个数：{zeros}    ·    成功场景个数：{ones}    ·    成功率：{ratio}"
                                  + (f"    ·    无数据：{missing}" if missing else ""))
        self.recommendation.setText("场景布放建议：等待搜索结束后，根据本次搜索结果生成。")
        self.recommendation_rectangles = []

    def set_search_recommendation(self, results, grid, *, finished=False):
        """Recommend only rectangles confirmed by this experiment's queries."""
        if not finished:
            self.recommendation_rectangles = []
            self.recommendation.setText("场景布放建议：等待搜索结束后，根据本次搜索结果生成。")
            return
        observed = {(point.a, point.b): point.target_value for point in results
                    if point.stage in ("seed_selection", "seed_filling")}
        points = [point for point, label in observed.items() if label == 1]
        self.recommendation.setText(self._recommendation_text(points, grid))

    def _recommendation_text(self, successful_points, grid):
        """Return inner rectangles using only the supplied search discoveries."""
        coordinates = {(a, b): (row, col)
                       for row, a in enumerate(grid.axis_a)
                       for col, b in enumerate(grid.axis_b)}
        positive = {coordinates[(a, b)]
                    for a, b in successful_points
                    if (a, b) in coordinates}
        rectangles = strict_rectangles(positive)
        self.recommendation_rectangles = [
            (grid.axis_a[r['row_min']], grid.axis_a[r['row_max']],
             grid.axis_b[r['col_min']], grid.axis_b[r['col_max']])
            for r in rectangles
        ]
        if not rectangles:
            return "场景布放建议：本次搜索尚未形成全部为关键场景的二维内接矩形。"
        suggestions = ["场景布放建议："]
        for index, rectangle in enumerate(rectangles, 1):
            a_min = grid.axis_a[rectangle["row_min"]]
            a_max = grid.axis_a[rectangle["row_max"]]
            b_min = grid.axis_b[rectangle["col_min"]]
            b_max = grid.axis_b[rectangle["col_max"]]
            unit = self.canvas.speed_unit
            suggestions.append(
                f"{index}. {variable_label(1, 'b', '速度')}：{full_precision(b_min)}～{full_precision(b_max)} {unit}；"
                f"{variable_label(1, 'a', '释放时间')}：{full_precision(a_min)}～{full_precision(a_max)} s；"
                f"场景数：{rectangle['area']}"
            )
        return "\n".join(suggestions)

    @staticmethod
    def filling_limit(nodes, rounds):
        return min(nodes, 1 + 4 * (rounds - 1))

    def set_limit(self, config):
        nodes = len(self.canvas.decision_grid.points)
        budget, fill = self.run_limits or (
            config.max_evaluations, self.filling_limit(nodes, config.filling_max_iterations))
        self.progress.setToolTip(
            f"智能体预算 {budget} 次 + 本次计入的填充上限 {fill} 次。\n"
            "填充上限取场景数与 1 + 4 ×（轮数上限 − 1）的较小值。跨阶段复验计次，缓存命中不计。\n"
            "一次决策或填充迭代可调用多次。算法可提前结束，预算使用率不一定达到 100%。")
        self.progress.setRange(0, budget + fill)
        self._show_calls(max(0, self.progress.value()))

    def _show_calls(self, total):
        limit = self.progress.maximum()
        self.progress.setValue(total)
        self.progress.setFormat(f"累计调用数字仿真次数 / 理论调用上限   {total} / {limit} 次  ({total/limit:.2%})")

    def set_search(self, trajectory, filling, config):
        self.canvas.set_data([], list(trajectory), filling)
        agent = sum(not p.cache_hit for p in trajectory)
        fill = sum(not p.cache_hit for p in filling)
        total = agent + fill
        self.set_limit(config)
        origin = ""
        if filling:
            seed = filling[0]
            source = "随机初值" if seed.kind == "random_initial" else "智能体初值"
            origin = f"   ·   {source} ({seed.a:g} s, {seed.b:g} {self.canvas.speed_unit})"
        self.summary.setText(f"累计调用数字仿真次数：{total} 次   ·   智能体 {agent} 次 + 种子填充 {fill} 次{origin}")
        self._show_calls(total)
        return total
