"""Fixed geographic bounds for the scene 4 diagram."""

import json
from math import ceil, cos, floor, isfinite, radians
from pathlib import Path

from PyQt6.QtCore import QIODevice, QObject, QSaveFile, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout,
)
from app.services.scenario_labels import entity_label


class TaskArea(QObject):
    changed = pyqtSignal()
    keys = ("west", "east", "south", "north")

    def __init__(self, path: Path, variables, fixed, latitude):
        super().__init__()
        self.path = path
        values = {v["source_column"]: v["values"] for v in variables}
        longitudes = [*(lon for lon, _ in fixed), *values["source_lon"], *values["waypoint_lon"]]
        latitudes = [*(lat for _, lat in fixed), *values["source_lat"], latitude]
        self.extent = (min(longitudes), max(longitudes), min(latitudes), max(latitudes))

        def padded(low, high, limit):
            extra = max((high-low) * .12, .001)
            return max(-limit, floor((low-extra)*1000)/1000), min(limit, ceil((high+extra)*1000)/1000)

        x0, x1, y0, y1 = self.extent
        self.default = (*padded(x0, x1, 180), *padded(y0, y1, 90))
        self.bounds = self.default
        self.size_m = self.estimate_size(self.bounds)
        self.warning = ""
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(cfg, dict):
                raise ValueError("任务配置格式错误")
            area = cfg.get("task_area")
            if area is not None:
                bounds = tuple(area[key] for key in self.keys)
                self.validate(bounds)
                size = self.estimate_size(bounds)
                if "width_m" in area or "height_m" in area:
                    size = (area["width_m"], area["height_m"])
                    self.validate_size(size)
                self.bounds = bounds
                self.size_m = size
        except (OSError, ValueError, TypeError, KeyError):
            self.warning = "任务区域配置无效，已按全部点位显示。请检查区域设置。"

    @staticmethod
    def estimate_size(bounds):
        """Fallback for older configs containing only geographic bounds."""
        west, east, south, north = bounds
        metres = radians(1) * 6371000
        return (round((east-west)*metres*cos(radians((north+south)/2)), 2),
                round((north-south)*metres, 2))

    @staticmethod
    def validate_size(size):
        if not all(type(v) in (float, int) and isfinite(v) and v > 0 for v in size):
            raise ValueError("横向和纵向距离必须是正数，单位为米。")

    def validate(self, bounds):
        west, east, south, north = bounds
        if (not all(type(v) in (float, int) for v in bounds)
                or not -180 <= west < east <= 180 or not -90 <= south < north <= 90):
            raise ValueError("请检查经纬度范围，西界应小于东界，南界应小于北界。")
        x0, x1, y0, y1 = self.extent
        if not (west <= x0 <= x1 <= east and south <= y0 <= y1 <= north):
            raise ValueError(
                f"区域需覆盖{entity_label(4, 'searcher', '搜索者')}、目标、"
                f"{entity_label(4, 'waypoint', '航路点')}和全部{entity_label(4, 'decoy', '诱饵')}位置。"
                "可点击“覆盖全部点位”恢复推荐范围。"
            )

    def save(self, bounds, size=None):
        self.validate(bounds)
        if size is None:
            size = self.size_m if bounds == self.bounds else self.estimate_size(bounds)
        self.validate_size(size)
        config = json.loads(self.path.read_text(encoding="utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("任务配置格式错误")
        config["task_area"] = dict(zip(self.keys, bounds))
        config["task_area"].update(width_m=size[0], height_m=size[1])
        data = (json.dumps(config, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        file = QSaveFile(str(self.path))
        if not file.open(QIODevice.OpenModeFlag.WriteOnly) or file.write(data) != len(data) or not file.commit():
            raise OSError(file.errorString())
        self.bounds = bounds
        self.size_m = size
        self.warning = ""
        self.changed.emit()

    def edit(self, parent):
        dialog = QDialog(parent)
        dialog.setWindowTitle("任务区域设置")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("固定布放图示的经纬度范围，保持试验取值域不变。"))
        form = QFormLayout()
        boxes = []
        for title, value, limit in zip(("西界经度", "东界经度", "南界纬度", "北界纬度"),
                                       self.bounds, (180, 180, 90, 90)):
            box = QDoubleSpinBox()
            box.setDecimals(10)
            box.setRange(-limit, limit)
            box.setSingleStep(.001)
            box.setSuffix("°")
            box.setValue(value)
            boxes.append(box)
            form.addRow(title, box)
        distances = []
        for title, value in zip(("横向距离", "纵向距离"), self.size_m):
            box = QDoubleSpinBox()
            box.setRange(.01, 41000000)
            box.setSuffix(" m")
            box.setValue(value)
            distances.append(box)
            form.addRow(title, box)

        def update_distances():
            bounds = tuple(box.value() for box in boxes)
            size = self.size_m if bounds == self.bounds else self.estimate_size(bounds)
            for box, value in zip(distances, size):
                box.setValue(value)

        for box in boxes:
            box.valueChanged.connect(update_distances)
        layout.addLayout(form)
        layout.addWidget(QLabel("修改边界后会估算距离，可按任务实际尺寸调整。"))
        row = QHBoxLayout()
        restore = QPushButton("覆盖全部点位")
        save = QPushButton("保存区域")
        save.setObjectName("primary")
        cancel = QPushButton("取消")
        row.addWidget(restore)
        row.addStretch()
        row.addWidget(cancel)
        row.addWidget(save)
        layout.addLayout(row)

        def use_default():
            for box, value in zip(boxes, self.default):
                box.setValue(value)

        def apply():
            try:
                self.save(tuple(box.value() for box in boxes), tuple(box.value() for box in distances))
            except (ValueError, OSError) as exc:
                QMessageBox.warning(dialog, "无法保存任务区域", str(exc))
                return
            dialog.accept()

        restore.clicked.connect(use_default)
        cancel.clicked.connect(dialog.reject)
        save.clicked.connect(apply)
        dialog.exec()
