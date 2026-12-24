"""Shared project log viewer for experiment tabs."""

from datetime import datetime
from pathlib import Path

from PyQt6.QtGui import QTextCursor
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout, QWidget


class ExperimentLog(QWidget):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        self.path_label = QLabel()
        self.path_label.setObjectName("muted")
        toolbar.addWidget(self.path_label, 1)
        self.reload_button = QPushButton("加载历史记录")
        self.clear_button = QPushButton("清空当前页")
        for button in (self.reload_button, self.clear_button):
            button.setMinimumHeight(28)
            toolbar.addWidget(button)
        layout.addLayout(toolbar)
        self.editor = QTextEdit()
        self.editor.setReadOnly(True)
        layout.addWidget(self.editor, 1)
        self.reload_button.clicked.connect(self.load_history)
        self.clear_button.clicked.connect(self.editor.clear)
        self.load_history()

    def _status(self, message="", error=""):
        self.path_label.setText(f"项目日志：logs/{self.path.name}{message}")
        self.path_label.setToolTip(f"{self.path}\n{error}".rstrip())

    def load_history(self):
        try:
            content = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            content = ""
        except (OSError, UnicodeError) as exc:
            self._status("（读取失败）", exc)
            return
        self._status()
        self.editor.setPlainText(content.rstrip("\n"))
        self.editor.moveCursor(QTextCursor.MoveOperation.End)

    def append(self, message, section=False):
        entry = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        cursor = self.editor.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.editor.document().isEmpty():
            cursor.insertText("\n\n" if section else "\n")
        cursor.insertText(entry)
        self.editor.setTextCursor(cursor)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                if section and stream.tell():
                    stream.write("\n")
                stream.write(entry + "\n")
        except OSError as exc:
            self._status("（写入失败，仅在当前页显示）", exc)
        return entry
