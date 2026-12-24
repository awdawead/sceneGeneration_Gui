"""Small reusable detail panel for scenario 03 states."""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QGroupBox, QLabel, QPushButton, QVBoxLayout


class PointDetails(QGroupBox):
    def __init__(self, domain, parent=None):
        super().__init__("当前搜索状态", parent)
        self.domain = domain
        self.label = QLabel("等待开始优化")
        self.label.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)

    def show_state(self, state, label=None, unique=None, step=None):
        coordinates = self.domain.state_to_coordinates(state)
        ids = self.domain.state_to_position_ids(state)
        lines = [
            f"位置编号：{ids[0]} / {ids[1]} / {ids[2]}",
            "经纬度：" + "，".join(f"{value:.8f}" for value in coordinates),
            f"场景结果：{label if label is not None else '—'}",
        ]
        if step is not None:
            lines.append(f"当前步数：{step}")
        if unique is not None:
            lines.append(f"去重后已评估 {unique} 个场景")
        self.label.setText("\n".join(lines))

    def clear(self):
        self.label.setText("等待开始优化")


class PointDetailsDialog(QDialog):
    """Movable point popup, matching the compact scenario-04 detail style."""

    def __init__(self, point, *, title="布放信息", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setObjectName("pointDetailsDialog")
        self.setMinimumWidth(310)
        self.setModal(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        label = QLabel(
            f"位置编号：{point['point_id']}\n"
            f"经度：{point['longitude']:.8f}°\n"
            f"纬度：{point['latitude']:.8f}°\n"
            f"场景结果：{point.get('outcome', '—')}\n"
            f"来源：{point.get('source', '位置目录')}"
        )
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(label)
        close_button = QPushButton("隐藏")
        close_button.clicked.connect(self.hide)
        layout.addWidget(close_button)
