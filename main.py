from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication, QMessageBox

from app.ui.main_window import MainWindow
from app.services.result_summary import APPLICATION_NAME


def _set_dark_title_bar(window):
    """Make the native Windows caption follow the application's dark theme."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = int(window.winId())
        dwmapi = ctypes.windll.dwmapi
        # DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_CAPTION_COLOR and
        # DWMWA_TEXT_COLOR. COLORREF values are encoded as 0x00BBGGRR.
        for attribute, value in ((20, 1), (35, 0x00261403), (36, 0x00FFF9F0)):
            color = ctypes.c_int(value)
            dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(color), ctypes.sizeof(color))
    except (AttributeError, OSError, TypeError):
        pass


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName(APPLICATION_NAME)
    app.setOrganizationName("Scientific Experiment Lab")
    style_path = Path(__file__).parent / "app" / "ui" / "styles" / "dark_theme.qss"
    app.setStyleSheet(style_path.read_text(encoding="utf-8").replace("url(", f"url({style_path.parent.as_posix()}/"))
    try:
        window = MainWindow()
    except (ValueError, OSError) as exc:
        QMessageBox.critical(None, "场景1初始化失败", str(exc))
        return 1
    window.show()
    _set_dark_title_bar(window)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
