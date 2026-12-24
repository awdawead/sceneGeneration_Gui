"""Shared coordinate-range and algorithm-parameter panel."""

from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QPushButton, QSpinBox, QVBoxLayout,
)


class DomainSpinBox(QDoubleSpinBox):
    def textFromValue(self, value):
        return f"{value:.12f}".rstrip("0").rstrip(".") or "0"


class ParameterPanel(QFrame):
    def __init__(self, names, ranges, settings, default_target, *,
                 on_edit, on_apply, on_target, hint="仅选择已有网格节点"):
        super().__init__()
        self.setObjectName("card")
        row_layout = QHBoxLayout(self)
        row_layout.setContentsMargins(14, 10, 14, 10)
        row_layout.setSpacing(14)
        self.domain_group = QGroupBox("决策变量")
        row_layout.addWidget(self.domain_group, 3)
        grid = QGridLayout(self.domain_group)
        grid.setContentsMargins(2, 0, 2, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        for column, title in enumerate(("变量", "最小值", "最大值", "间隔")):
            grid.addWidget(QLabel(title), 0, column)
            if column:
                grid.setColumnStretch(column, 1)
        self.domain_inputs = []
        for row, (name, setting) in enumerate(zip(names, ranges)):
            grid.addWidget(QLabel(name), row + 1, 0)
            widgets = {}
            for column, key in enumerate(("minimum", "maximum", "step"), 1):
                box = DomainSpinBox()
                box.setMinimumWidth(130)
                box.setDecimals(12)
                box.setRange(0 if key == "step" else -1e6, 1e6)
                if key == "step":
                    box.setSpecialValueText("非等间隔取值")
                box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
                box.setValue(setting[key])
                box.setToolTip(f"{name} · {hint}")
                box.valueChanged.connect(on_edit)
                grid.addWidget(box, row + 1, column)
                widgets[key] = box
            self.domain_inputs.append(widgets)
        self.apply_button = QPushButton("应用取值域")
        self.apply_button.setMinimumWidth(180)
        self.apply_button.clicked.connect(on_apply)
        options = QGroupBox("算法参数与取值域")
        row_layout.addWidget(options, 2)
        right = QVBoxLayout(options)
        right.setContentsMargins(2, 0, 2, 0)
        self.domain_title = QLabel()
        right.addWidget(self.domain_title)
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        self.settings = {}
        for row, (name, key, value, low, high) in enumerate(settings):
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
        self.target_box.setCurrentIndex(self.target_box.findData(default_target))
        self.target_box.currentIndexChanged.connect(on_target)
        controls.addWidget(self.target_box)
        controls.addStretch()
        right.addLayout(controls)

    def domain_values(self):
        return [
            {key: widget.value() for key, widget in row.items()}
            for row in self.domain_inputs
        ]
