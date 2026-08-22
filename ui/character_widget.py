"""Animated procedural character rendered above the floating island.

``CharacterAnimator`` is pure logic (no Qt): it holds the agent state and a
smoothed mouth level, and computes per-frame animation parameters (breathing,
blink, sway, gaze). ``CharacterWidget`` paints those parameters with QPainter
on one 33 ms QTimer — same low-CPU recipe as FloatingWidget.

Window geometry mirrors ui/floating_widget.py: frameless, translucent,
always-on-top Qt.Tool window positioned relative to the island via
``character.offset`` from config.
"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

CHAR_W = 140
CHAR_H = 190


def smooth_level(current: float, target: float,
                 attack: float = 0.45, release: float = 0.12) -> float:
    """One EMA step; rises fast (attack) so the mouth snaps open on speech,
    falls slowly (release) so it closes naturally."""
    k = attack if target > current else release
    return current + (target - current) * k


class CharacterAnimator:
    """State + smoothed mouth level -> animation parameters. No Qt."""

    def __init__(self) -> None:
        self.state = "IDLE"
        self.t = 0.0                       # seconds since start
        self._mouth_target = 0.0
        self.mouth = 0.0                   # smoothed 0..1
        self._blink_in = random.uniform(2.0, 6.0)   # seconds to next blink
        self._blink_left = 0.0             # >0 while blinking

    # ------------------------------------------------------------- inputs

    def set_state(self, state: str) -> None:
        if state == self.state:
            return
        self.state = state
        if state != "SPEAKING":
            self._mouth_target = 0.0

    def set_mouth_level(self, level: float) -> None:
        """Raw RMS from the TTS speaker (roughly 0..1)."""
        if self.state != "SPEAKING":
            return
        self._mouth_target = max(0.0, min(1.0, float(level) * 4.0))

    # -------------------------------------------------------------- tick

    def tick(self, dt: float = 0.033) -> None:
        self.t += dt
        # Decay toward closed even if no zero-level events arrive between
        # sentences, then apply smoothing.
        self._mouth_target *= 0.90
        self.mouth = smooth_level(self.mouth, self._mouth_target)

        if self._blink_left > 0.0:
            self._blink_left -= dt
        else:
            self._blink_in -= dt
            if self._blink_in <= 0.0:
                self._blink_left = 0.15
                self._blink_in = random.uniform(2.0, 6.0)

    # ------------------------------------------------------------ outputs

    def mouth_open(self) -> float:
        return self.mouth

    def eye_open(self) -> float:
        """0..1 lid opening (blinks squash it briefly)."""
        if self._blink_left <= 0.0:
            return 1.0
        phase = math.sin(math.pi * min(1.0, max(0.0, self._blink_left / 0.15)))
        return max(0.08, 1.0 - 0.92 * phase)

    def breath(self) -> float:
        """Gentle sinusoidal body scale factor."""
        return math.sin(self.t * 1.8)

    def sway(self) -> float:
        return math.sin(self.t * 1.1)

    def look(self) -> tuple[float, float]:
        """Gaze offset (-1..1, x right / y down) per state."""
        table = {
            "LISTENING": (0.0, 0.25),          # attentive, slightly down
            "TRANSCRIBING": (0.35, -0.4),
            "THINKING": (0.5, -0.55),          # eyes up-side "thinking"
            "EXECUTING_TOOL": (0.3, 0.0),
            "ERROR": (0.0, 0.1),
        }
        return table.get(self.state, (0.0, 0.0))

    def brow_raise(self) -> float:
        return {"THINKING": 0.5, "EXECUTING_TOOL": 0.7,
                "ERROR": -0.6}.get(self.state, 0.0)


# Layout constants used by the painter.
_HEAD_R = 36.0
_BODY_W = 86.0


class CharacterWidget(QWidget):
    """Frameless always-on-top character window that follows the island."""

    def __init__(self, settings=None, island=None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.settings = settings
        self.island = island
        self.animator = CharacterAnimator()

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Purely decorative: it must never steal hover/clicks — especially
        # from the island's gear/close buttons it may visually overlap.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        scale = self._scale()
        self.setFixedSize(int(CHAR_W * scale), int(CHAR_H * scale))

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------- config

    def _scale(self) -> float:
        try:
            value = self.settings.get("character.scale", 1.0)
            return max(0.5, min(2.0, float(value)))
        except Exception:
            return 1.0

    def _offset(self) -> tuple[int, int]:
        try:
            ox, oy = self.settings.get("character.offset", [0, -180])
            s = self._scale()
            return int(ox * s), int(oy * s)
        except Exception:
            return 0, -180

    def follow_island(self, island_pos) -> None:
        ox, oy = self._offset()
        self.move(island_pos.x() + ox, island_pos.y() + oy)

    # --------------------------------------------------------------- state

    def set_state(self, state: str) -> None:
        self.animator.set_state(state)

    def set_mouth_level(self, level: float) -> None:
        self.animator.set_mouth_level(level)

    # ----------------------------------------------------------- animation

    def _tick(self) -> None:
        self.animator.tick(0.033)
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.island is not None:
            self.follow_island(self.island.pos())

    # ---------------------------------------------------------------- paint

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint(painter)
        finally:
            painter.end()

    def _paint(self, painter: QPainter) -> None:
        a = self.animator
        w, h = self.width(), self.height()
        s = w / CHAR_W
        breath = a.breath()
        cx = w / 2 + a.sway() * w * 0.012

        head_r = _HEAD_R * s
        body_top = h * 0.62
        body_h = h - body_top - 6 + breath * head_r * 0.12
        body_w = _BODY_W * s * (1.0 - breath * 0.008)
        accent = QColor("#a78bfa")

        # ---- body
        body = QRectF(cx - body_w / 2, body_top, body_w, body_h)
        bp = QPainterPath()
        bp.addRoundedRect(body, body_w * 0.42, body_w * 0.42)
        painter.fillPath(bp, QColor("#312e52"))
        painter.setPen(QPen(QColor(255, 255, 255, 30), 1))
        painter.drawPath(bp)
        collar = QRectF(cx - body_w * 0.28, body_top + 2,
                        body_w * 0.56, body_w * 0.14)
        cp = QPainterPath()
        cp.addRoundedRect(collar, collar.height() / 2, collar.height() / 2)
        painter.fillPath(cp, accent)

        # ---- head
        head_cy = h * 0.32 + breath * head_r * 0.06
        head = QPointF(cx, head_cy)
        hp = QPainterPath()
        hp.addEllipse(head, head_r, head_r * 0.95)
        painter.fillPath(hp, QColor("#f2d3bd"))
        painter.setPen(QPen(QColor(0, 0, 0, 36), 1))
        painter.drawPath(hp)

        # ---- hair (top cap + side strands)
        cap_rect = QRectF(head.x() - head_r * 1.15, head.y() - head_r * 1.1,
                          head_r * 2.3, head_r * 1.02)
        hair_cap = QPainterPath()
        hair_cap.addEllipse(QPointF(head.x(), head.y() - head_r * 0.18),
                            head_r * 1.04, head_r * 0.92)
        painter.save()
        painter.setClipRect(cap_rect)
        painter.fillPath(hair_cap, QColor("#4c3a63"))
        painter.restore()
        for side in (-1, 1):
            strand = QPainterPath()
            strand.addRoundedRect(
                QRectF(head.x() + side * head_r * 0.82,
                       head.y() - head_r * 0.55,
                       head_r * 0.34, head_r * 1.9),
                head_r * 0.17, head_r * 0.17)
            painter.fillPath(strand, QColor("#4c3a63"))

        # ---- eyes
        look_x, look_y = a.look()
        eye_dx = head_r * 0.42
        eye_dy = head_r * 0.06
        eye_r = head_r * 0.16
        openness = a.eye_open()
        for side in (-1, 1):
            ex = head.x() + side * eye_dx + look_x * head_r * 0.10
            ey = head.y() + eye_dy + look_y * head_r * 0.12
            eh = eye_r * 2.0 * openness
            ep = QPainterPath()
            ep.addEllipse(QPointF(ex, ey), eye_r, eh / 2)
            painter.fillPath(ep, QColor("#2d2440"))
            if openness > 0.35:
                hl = QPainterPath()
                hl.addEllipse(QPointF(ex - eye_r * 0.3, ey - eh * 0.18),
                              eye_r * 0.28, eye_r * 0.28)
                painter.fillPath(hl, QColor("#ffffff"))

        # ---- brows
        brow_raise = a.brow_raise()
        brow_y = head.y() + eye_dy - head_r * 0.30 - brow_raise * head_r * 0.10
        tilt = 0.14 if a.state == "ERROR" else 0.03
        pen = QPen(QColor("#4c3a63"), max(1.5, head_r * 0.07))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        for side in (-1, 1):
            bx = head.x() + side * eye_dx
            painter.drawLine(
                QPointF(bx - head_r * 0.13, brow_y + side * tilt * head_r * 0.25),
                QPointF(bx + head_r * 0.13, brow_y))

        # ---- mouth (driven by live audio amplitude while SPEAKING)
        mo = a.mouth_open()
        mouth_y = head.y() + head_r * 0.48
        mw = head_r * (0.22 + 0.10 * mo)
        mh = max(1.5, head_r * (0.05 + 0.38 * mo))
        mp = QPainterPath()
        mp.addRoundedRect(QRectF(head.x() - mw / 2, mouth_y - mh / 2, mw, mh),
                          mh / 2, mh / 2)
        painter.fillPath(mp, QColor("#7c3f52") if mo < 0.15
                         else QColor("#5b2733"))

        # ---- blush
        blush_a = 40 if a.state != "IDLE" else 26
        for side in (-1, 1):
            bl = QPainterPath()
            bl.addEllipse(QPointF(head.x() + side * head_r * 0.62,
                                  head.y() + head_r * 0.34),
                          head_r * 0.14, head_r * 0.09)
            color = QColor("#ef8b8b")
            color.setAlpha(blush_a)
            painter.fillPath(bl, color)

        # ---- state halo dot above the head (mirrors STATE_COLORS accents)
        from ui.styles import STATE_COLORS
        halo = QColor(STATE_COLORS.get(a.state, STATE_COLORS["IDLE"])[0])
        halo.setAlpha(70)
        pulse = 0.5 + 0.5 * math.sin(a.t * 3.0)
        dot_r = head_r * (0.09 + 0.02 * pulse)
        dp = QPainterPath()
        dp.addEllipse(QPointF(head.x(), head.y() - head_r * 1.28), dot_r, dot_r)
        painter.fillPath(dp, halo)
