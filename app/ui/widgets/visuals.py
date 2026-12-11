"""Static, presentation-only decorations and scalable cyan icons."""

from functools import lru_cache

from PyQt6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt6.QtSvg import QSvgRenderer
from PyQt6.QtWidgets import QFrame, QGroupBox, QHBoxLayout, QLabel, QSizePolicy, QWidget


_ICONS = {
    "layers": '<path d="m3 7 9-5 9 5-9 5Z M3 12l9 5 9-5 M3 17l9 5 9-5"/>',
    "settings": '<path d="m10 2 4 0 1 3 3-1 2 3-2 3 3 2-1 4-4 0-1 4-4 1-2-3-3 1-2-4 3-2-1-3 3-2Z"/><circle cx="12" cy="11" r="3"/>',
    "pulse": '<path d="M2 12h5l3-9 4 18 3-9h5"/>',
    "flask": '<path d="M8 2h8 M10 2v7L4 20q-1 2 2 2h12q3 0 2-2L14 9V2 M7 15h10"/>',
    "network": '<circle cx="12" cy="4" r="3"/><circle cx="4" cy="18" r="3"/><circle cx="20" cy="18" r="3"/><path d="m10 6-4 9 M14 6l4 9 M7 18h10"/>',
    "play": '<path d="m8 4 12 8-12 8Z" fill="#67e8f9"/>',
    "pause": '<path d="M7 4v16 M17 4v16" stroke-width="4"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="1" fill="#67e8f9"/>',
    "reset": '<path d="M19 7a8 8 0 1 0 1 8 M19 2v6h-6"/>',
    "export": '<path d="M12 2v13 m-5-5 5 5 5-5 M4 16v5h16v-5"/>',
    "chart": '<path d="M4 20V10 M10 20V4 M16 20v-8 M22 20V7"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><path d="M12 0v5 M19 12h5"/>',
    "log": '<path d="M5 2h11l4 4v16H5Z M15 2v5h5 M8 11h9 M8 15h9 M8 19h6"/>',
}


@lru_cache(maxsize=24)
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


def section_heading(text, icon):
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(2, 0, 0, 0)
    layout.setSpacing(10)
    mark = QLabel()
    mark.setPixmap(tech_icon(icon).pixmap(QSize(24, 24)))
    label = QLabel(text)
    label.setObjectName("navTitle")
    layout.addWidget(mark)
    layout.addWidget(label, 1)
    return row


class HeaderBanner(QFrame):
    """Paint a subtle wave header behind real title widgets."""

    def __init__(self):
        super().__init__()
        self.setObjectName("headerBanner")
        self.setMinimumHeight(62)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        gradient = QLinearGradient(0, 0, w, h)
        gradient.setColorAt(0, QColor("#10435b"))
        gradient.setColorAt(0.25, QColor("#031b30"))
        gradient.setColorAt(1, QColor("#031426"))
        painter.fillRect(self.rect(), gradient)
        painter.save()
        painter.setClipRect(QRectF(w*0.28, 0, w*0.47, h))
        for i in range(19):
            path = QPainterPath(QPointF(w*0.24, h*0.7+i*2))
            path.cubicTo(w*0.46, h*1.6-i, w*0.47, -h+i*1.8, w*0.61, h*0.25+i*2)
            path.cubicTo(w*0.76, h*1.3+i, w*0.81, -h, w*0.94, h*0.15)
            painter.setPen(QPen(QColor(15, 151, 231, 25+i*2), 0.8))
            painter.drawPath(path)
        painter.restore()
        line = QLinearGradient(0, 0, w, 0)
        for stop, color in ((0, "#17465e"), (0.32, "#1ddded"), (0.65, "#11617f"), (1, "#17465e")):
            line.setColorAt(stop, QColor(color))
        painter.fillRect(QRectF(0, h-1.5, w, 1.5), line)


class PanelGroup(QGroupBox):
    """Keep the native group and its contents; draw only a custom heading."""

    def __init__(self, title, icon):
        super().__init__(title)
        self.setProperty("panel", True)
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
