"""Floating widget — a tiny frameless, always-on-top, draggable indicator.

States are rendered as a softly glowing circle. Animations are a single
QTimer-driven paint (low CPU); no shadows, no heavy effects.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QWidget

from ui.styles import STATE_COLORS

SIZE = 36


class FloatingWidget(QWidget):
    def __init__(self, settings=None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.settings = settings
        self._state = "IDLE"
        self._pulse = 0.0
        self._drag_offset: QPoint | None = None

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setFixedSize(SIZE + 12, SIZE + 12)
        self._apply_position()

        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------- position

    def _apply_position(self) -> None:
        if self.settings is not None:
            x, y = self.settings.get("general.widget_position", [20, 120])
            self.move(int(x), int(y))

    def save_position(self) -> None:
        if self.settings is not None:
            pos = self.pos()
            self.settings.set("general.widget_position", [pos.x(), pos.y()])
            self.settings.save()

    # ----------------------------------------------------------------- state

    def set_state(self, state: str) -> None:
        self._state = state
        self.setToolTip(f"LocalVoiceAgent — {state}")
        self.update()

    # ------------------------------------------------------------- dragging

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_offset is not None:
            self._drag_offset = None
            self.save_position()
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self.hide()

    # ------------------------------------------------------------ animation

    def _tick(self) -> None:
        self._pulse = (self._pulse + 0.15) % 6.2832
        self.update()

    # ----------------------------------------------------------------- paint

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            # Everything in try/finally so an exception mid-paint can never
            # leave the QPainter active on the backing store (which Qt then
            # complains about with "endPaint() called with active painter").
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            color_hex, _label = STATE_COLORS.get(self._state, STATE_COLORS["IDLE"])
            base = QColor(color_hex)

            center = QPointF(self.width() / 2, self.height() / 2)
            radius = SIZE / 2
            if self._state in ("LISTENING", "SPEAKING"):
                # Gentle breathing ring.
                ring = radius + 4 + 2 * (1 + _sin(self._pulse))
                painter.setPen(Qt.PenStyle.NoPen)
                glow = QColor(base)
                glow.setAlpha(60)
                painter.setBrush(glow)
                painter.drawEllipse(center, ring, ring)
            elif self._state == "THINKING":
                # Slow spin arc (purple) — cheap: two arcs per frame.
                painter.setPen(Qt.PenStyle.NoPen)
                halo = QColor(base)
                halo.setAlpha(40)
                painter.setBrush(halo)
                painter.drawEllipse(center, radius + 4, radius + 4)
                path = QPainterPath()
                path.arcMoveTo(
                    center.x() - radius - 4, center.y() - radius - 4,
                    2 * (radius + 4), 2 * (radius + 4), self._pulse * 57.3
                )
                path.arcTo(
                    center.x() - radius - 4, center.y() - radius - 4,
                    2 * (radius + 4), 2 * (radius + 4), self._pulse * 57.3, 120
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                pen = painter.pen()
                pen.setWidth(2)
                pen.setColor(base)
                painter.setPen(pen)
                painter.drawPath(path)
                painter.setBrush(base)
                painter.drawEllipse(center, radius - 4, radius - 4)
                return

            # Core circle.
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(base)
            painter.drawEllipse(center, radius, radius)

            # Inner highlight for depth (single ellipse, cheap).
            highlight = QColor("#ffffff")
            highlight.setAlpha(70)
            painter.setBrush(highlight)
            painter.drawEllipse(QPointF(center.x() - radius * 0.25, center.y() - radius * 0.25),
                                radius * 0.35, radius * 0.3)
        finally:
            painter.end()


def _sin(value: float) -> float:
    import math

    return math.sin(value)
