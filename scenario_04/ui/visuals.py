"""Panel decorations bundled with scenario 04."""

from functools import lru_cache

from PyQt6.QtCore import QByteArray, QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QSizePolicy, QWidget


def panel_heading(title):
    row = QHBoxLayout()
    row.setSpacing(9)
    label = QLabel(title) if isinstance(title, str) else title
    label.setObjectName("sectionTitle")
    label.setMinimumHeight(30)
    row.addWidget(label, 1)
    return row


_ICONS = {
    "layers": '<path d="m3 7 9-5 9 5-9 5Z M3 12l9 5 9-5 M3 17l9 5 9-5"/>',
    "settings": '<path d="m10 2 4 0 1 3 3-1 2 3-2 3 3 2-1 4-4 0-1 4-4 1-2-3-3 1-2-4 3-2-1-3 3-2Z"/><circle cx="12" cy="11" r="3"/>',
    "pulse": '<path d="M2 12h5l3-9 4 18 3-9h5"/>',
    "play": '<path d="m8 4 12 8-12 8Z" fill="#67e8f9"/>',
    "pause": '<path d="M7 4v16 M17 4v16" stroke-width="4"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="1" fill="#67e8f9"/>',
    "reset": '<path d="M19 7a8 8 0 1 0 1 8 M19 2v6h-6"/>',
    "export": '<path d="M12 2v13 m-5-5 5 5 5-5 M4 16v5h16v-5"/>',
    "chart": '<path d="M4 20V10 M10 20V4 M16 20v-8 M22 20V7"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><path d="M12 0v5 M19 12h5"/>',
    "log": '<path d="M5 2h11l4 4v16H5Z M15 2v5h5 M8 11h9 M8 15h9 M8 19h6"/>',
}

_PANEL_STYLE = """
QGroupBox[panel="true"] { background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #0c3549,stop:0.25 #09293d,stop:1 #061d31); border: 1px solid #25a1b8; border-radius: 12px; margin-top: 0; padding: 44px 12px 12px; }
QGroupBox[panel="true"]::title { color: transparent; padding: 0; }
"""


@lru_cache
def tech_icon(name):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 26 26">'
           '<g transform="translate(1 1)" fill="none" stroke="#67e8f9" stroke-width="1.7" '
           'stroke-linecap="round" stroke-linejoin="round">' + _ICONS[name] + '</g></svg>')
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    pixmap = QPixmap(96, 96)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    pixmap.setDevicePixelRatio(3)
    return QIcon(pixmap)


class PanelGroup(QGroupBox):
    """Keep the native group and its contents; draw only a custom heading."""

    def __init__(self, title, icon):
        super().__init__(title)
        self.setProperty("panel", True)
        self.setStyleSheet(_PANEL_STYLE)
        self._heading_icon = icon

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        tech_icon(self._heading_icon).paint(painter, 16, 10, 22, 22)
        font = painter.font()
        font.setPixelSize(17)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#e0f2fe"))
        painter.drawText(QRectF(45, 8, self.width()-60, 26), Qt.AlignmentFlag.AlignVCenter, self.title())
        painter.setPen(QPen(QColor("#24536a"), 1))
        painter.drawLine(QPointF(14, 39), QPointF(self.width()-14, 39))


class StatusDecoration(QWidget):
    """A static isometric illustration, with no data or task state attached."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(90)
        self.setMaximumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.width()/2, self.height()*0.58)
        scale = min(self.width()/230, self.height()/170)
        painter.scale(scale, scale)
        ground = QPolygonF([QPointF(0, 7), QPointF(92, 52), QPointF(0, 91), QPointF(-92, 52)])
        painter.setPen(QPen(QColor(14, 196, 220, 50), 1))
        painter.setBrush(QColor(0, 183, 216, 12))
        painter.drawPolygon(ground)
        for x, y in ((-34, 13), (34, 13), (0, -40)):
            top = [QPointF(x, y-23), QPointF(x+34, y-6), QPointF(x, y+11), QPointF(x-34, y-6)]
            faces = [top, [top[3], top[2], QPointF(x, y+56), QPointF(x-34, y+39)],
                     [top[2], top[1], QPointF(x+34, y+39), QPointF(x, y+56)]]
            for face, alpha in zip(faces, (35, 14, 25)):
                painter.setPen(QPen(QColor(38, 212, 234, 145), 0.9))
                painter.setBrush(QColor(3, 194, 216, alpha))
                painter.drawPolygon(QPolygonF(face))
        painter.setPen(QPen(QColor(0, 232, 242, 140), 1.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(QPolygonF([QPointF(0, 18), QPointF(80, 54), QPointF(0, 85), QPointF(-80, 54)]))
