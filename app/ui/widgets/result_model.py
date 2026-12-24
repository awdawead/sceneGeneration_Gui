from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt
from app.services.scenario_labels import variable_label
from app.services.result_summary import discovery_round


class ResultTableModel(QAbstractTableModel):
    """Show seed endpoints separately from raw query events."""

    def __init__(self, seed_mode: bool = False, critical_mode: bool = False, speed_unit="kn") -> None:
        super().__init__()
        self.rows = []
        self.seed_mode = seed_mode
        self.critical_mode = critical_mode
        self.history = []
        self.headers = (
            ["序号", f"{variable_label(1, 'a', '释放时间')}(s)",
             f"{variable_label(1, 'b', '速度')}({speed_unit})", "二值结果", "发现轮次", "确认状态"]
            if seed_mode else ["序号", f"{variable_label(1, 'a', '释放时间')}(s)",
                               f"{variable_label(1, 'b', '速度')}({speed_unit})", "二值结果", "发现轮次", "搜索策略", "耗时(ms)"]
            if critical_mode else
            ["评估序号", f"{variable_label(1, 'a', '释放时间')}(s)",
             f"{variable_label(1, 'b', '速度')}({speed_unit})", "二值结果", "行", "列", "决策/轮次", "动作", "评估类型", "缓存命中", "确认种子", "耗时(ms)", "阶段", "关键场景"]
        )

    def set_rows(self, rows, history=()) -> None:
        self.beginResetModel()
        self.rows = list(rows)
        self.history = list(history)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(self.headers)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        point = self.rows[index.row()]
        if self.seed_mode:
            values = [
                index.row() + 1, f"{point.a:g}", f"{point.b:g}", int(point.score),
                discovery_round(point, self.history), "有效" if point.confirmed else "待确认",
            ]
        else:
            kind = {"start": "起点", "active": "策略评估", "refinement": "边界细化",
                    "initial_seed": "初值复验", "random_initial": "随机初始点", "local_expansion": "局部扩展", "global_random": "全局探索",
                    "single_trial": "单次试验"}
            strategy = "全局跳转" if point.kind == "active" and point.action == 8 else kind.get(point.kind, point.kind)
            values = [
                point.iteration, f"{point.a:g}", f"{point.b:g}", int(point.target_value),
                point.grid_row, point.grid_col, point.decision,
                "—" if point.action is None else point.action, strategy,
                "是" if point.cache_hit else "否", "是" if point.confirmed_seed else "否",
                point.elapsed_ms, {"seed_filling": "种子填充场景优化", "seed_selection": "强化学习初值生成",
                                   "single_trial": "单次试验"}.get(point.stage, point.stage),
                "是" if point.is_critical else ("否" if point.stage == "seed_filling" else "—"),
            ]
            if self.critical_mode:
                values = [index.row()+1, f"{point.a:g}", f"{point.b:g}", int(point.target_value),
                          "—" if point.stage == "single_trial" else point.decision, strategy, point.elapsed_ms]
        value = values[index.column()]
        return "—" if value is None else value

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return super().headerData(section, orientation, role)
