from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from app.ui.main_window import MainWindow
from app.services.result_summary import APPLICATION_NAME

#guofengbei··111111
def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName(APPLICATION_NAME)
    app.setOrganizationName("Scientific Experiment Lab")
    style_path = Path(__file__).parent / "app" / "ui" / "styles" / "dark_theme.qss"
    app.setStyleSheet(style_path.read_text(encoding="utf-8").replace("url(", f"url({style_path.parent.as_posix()}/"))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
