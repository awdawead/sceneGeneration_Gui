"""Point detail panel used by the scenario 4 slice views."""

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout


class PointDetails(QFrame):
    def __init__(self, variables, parent=None):
        super().__init__(parent)
        self.variables = variables
        self.state = None
        self.search = False
        self.setObjectName("pointDetails")
        self.title = QLabel("点详情")
        self.title.setStyleSheet("font-weight: bold; color: #e0f2fe;")
        self.content = QLabel("未选择节点")
        self.content.setWordWrap(True)
        self.content.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.addWidget(self.title)
        layout.addWidget(self.content)
        self.hide()

    def show_point(self, state, search, axes):
        self.state = tuple(state) if state is not None else None
        self.search = bool(search)
        if self.state is None:
            self.content.setText("未选择节点")
            return
        lines = []
        for index, (variable, value) in enumerate(zip(self.variables, self.state)):
            name = variable.get("source_column", variable.get("generic_name", f"x{index + 1}"))
            values = variable.get("values", ())
            physical = values[value] if isinstance(value, int) and value < len(values) else value
            lines.append(f"{name}: {physical:g}" if isinstance(physical, (int, float)) else f"{name}: {physical}")
        lines.append("来源：搜索结果" if self.search else "来源：真值数据")
        self.content.setText("\n".join(lines))

    def update_color(self, label):
        if label is None:
            self.title.setText("点详情")
            self.title.setStyleSheet("font-weight: bold; color: #e0f2fe;")
        elif int(label) == 1:
            self.title.setText("点详情 · 结果1")
            self.title.setStyleSheet("font-weight: bold; color: #ec4899;")
        else:
            self.title.setText("点详情 · 结果0")
            self.title.setStyleSheet("font-weight: bold; color: #60a5fa;")

    def present(self):
        self.show()
