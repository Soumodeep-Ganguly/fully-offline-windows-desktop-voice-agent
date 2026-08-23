"""Animated procedural chibi character rendered above the floating island.

``CharacterAnimator`` is pure logic (no Qt): it holds the agent state and a
smoothed mouth level, and computes per-frame animation parameters (breathing,
blink, sway, gaze, eased hand poses). ``CharacterWidget`` paints those
parameters with QPainter on one 33 ms QTimer — same low-CPU recipe as
FloatingWidget.

Window geometry mirrors ui/floating_widget.py: frameless, translucent,
always-on-top Qt.Tool window positioned relative to the island via
``character.offset`` from config.
"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

CHAR_W = 140
CHAR_H = 200


def smooth_level(current: float, target: float,
                 attack: float = 0.45, release: float = 0.12) -> float:
    """One EMA step; rises fast (attack) so the mouth snaps open on speech,
    falls slowly (release) so it closes naturally."""
    k = attack if target > current else release
    return current + (target - current) * k


# Hand positions per state, normalized to the widget rect (x, y).
HAND_POSES = {
    "IDLE": ((0.25, 0.66), (0.75, 0.66)),
    "LISTENING": ((0.25, 0.66), (0.72, 0.36)),      # right hand cupped to ear
    "TRANSCRIBING": ((0.26, 0.67), (0.70, 0.38)),
    "THINKING": ((0.27, 0.68), (0.58, 0.42)),       # finger to chin
    "EXECUTING_TOOL": ((0.34, 0.56), (0.66, 0.56)), # hands forward, busy
    "SPEAKING": ((0.20, 0.60), (0.80, 0.60)),       # expressive, open
    "ERROR": ((0.22, 0.48), (0.78, 0.48)),          # hands raised, worried
}


class CharacterAnimator:
    """State + smoothed mouth level -> animation parameters. No Qt."""

    def __init__(self) -> None:
        self.state = "IDLE"
        self.t = 0.0                       # seconds since start
        self._mouth_target = 0.0
        self.mouth = 0.0                   # smoothed 0..1
        self._blink_in = random.uniform(2.0, 6.0)   # seconds to next blink
        self._blink_left = 0.0             # >0 while blinking
        self.hands = HAND_POSES["IDLE"]    # eased toward HAND_POSES[state]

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

        # Ease hands toward this state's pose.
        target_l, target_r = HAND_POSES.get(self.state, HAND_POSES["IDLE"])
        hl, hr = self.hands
        ease = lambda cur, tgt: tuple(c + (n - c) * 0.12 for c, n in zip(cur, tgt))
        self.hands = (ease(hl, target_l), ease(hr, target_r))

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
        """Gentle sinusoidal body motion."""
        return math.sin(self.t * 1.8)

    def sway(self) -> float:
        """Slow side-to-side sway, also drives twin-tail swing."""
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
        """>0 surprised/thinking, <0 worried."""
        return {"THINKING": 0.5, "EXECUTING_TOOL": 0.7,
                "ERROR": -0.6}.get(self.state, 0.0)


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
            ox, oy = self.settings.get("character.offset", [-30, -190])
            s = self._scale()
            return int(ox * s), int(oy * s)
        except Exception:
            return -30, -190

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
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            self._paint(painter)
        finally:
            painter.end()

    # ---- palette ----
    HAIR_DARK = "#3a2c50"
    HAIR_LIGHT = "#54406e"
    SKIN = "#f5d9c8"
    SKIN_SHADE = "#eac4b0"
    DRESS_TOP = "#463a75"
    DRESS_BOT = "#332a57"
    OUTLINE = QColor(40, 30, 60, 110)
    EYE = "#241d38"

    def _paint(self, painter: QPainter) -> None:
        from ui.styles import STATE_COLORS

        a = self.animator
        w, h = self.width(), self.height()
        s = w / CHAR_W
        breath = a.breath()
        sway = a.sway()
        cx = w / 2 + sway * 2.0 * s

        accent_hex = STATE_COLORS.get(a.state, STATE_COLORS["IDLE"])[0]
        accent = QColor(accent_hex)

        head_r = 34.0 * s
        head = QPointF(cx, 58.0 * s + breath * 2.0 * s)

        # ---------------------------------------------------------- back hair
        back = QPainterPath()
        back.addEllipse(head, head_r * 1.14, head_r * 1.08)
        # hair falling behind the shoulders
        back.addRoundedRect(QRectF(head.x() - head_r * 0.95,
                                   head.y(), head_r * 1.9, head_r * 1.7),
                            head_r * 0.5, head_r * 0.5)
        painter.fillPath(back, QColor(self.HAIR_DARK))

        # twin-tails (drawn behind everything else, swing with the sway)
        for side in (-1.0, 1.0):
            anchor = QPointF(head.x() + side * head_r * 0.92,
                             head.y() - head_r * 0.12)
            painter.save()
            painter.translate(anchor)
            painter.rotate(side * (sway * 6.0 + breath * 2.0))
            tail = QPainterPath()
            tail.addRoundedRect(QRectF(-head_r * 0.20, 0.0,
                                       head_r * 0.40, head_r * 1.55),
                                head_r * 0.20, head_r * 0.20)
            grad = QLinearGradient(0, 0, 0, head_r * 1.55)
            grad.setColorAt(0.0, QColor(self.HAIR_LIGHT))
            grad.setColorAt(1.0, QColor(self.HAIR_DARK))
            painter.fillPath(tail, QBrush(grad))
            painter.restore()

        # ------------------------------------------------------------ body
        body_top = 92.0 * s
        body_h = h - body_top - 8.0 * s + breath * 2.0 * s
        half_top, half_bot = 23.0 * s, 37.0 * s
        dress = QPainterPath()
        dress.moveTo(cx - half_top, body_top)
        dress.lineTo(cx + half_top, body_top)
        dress.quadTo(cx + half_bot + 6.0 * s, body_top + body_h * 0.65,
                     cx + half_bot, body_top + body_h)
        dress.lineTo(cx - half_bot, body_top + body_h)
        dress.quadTo(cx - half_bot - 6.0 * s, body_top + body_h * 0.65,
                     cx - half_top, body_top)
        dress.closeSubpath()
        dgrad = QLinearGradient(cx, body_top, cx, body_top + body_h)
        dgrad.setColorAt(0.0, QColor(self.DRESS_TOP))
        dgrad.setColorAt(1.0, QColor(self.DRESS_BOT))
        painter.fillPath(dress, QBrush(dgrad))
        painter.setPen(QPen(self.OUTLINE, 1.2))
        painter.drawPath(dress)

        # soft shadow under the chin
        shadow = QPainterPath()
        shadow.addEllipse(QPointF(cx, body_top + 4.0 * s),
                          head_r * 0.55, 5.0 * s)
        shade = QColor("#000000")
        shade.setAlpha(45)
        painter.fillPath(shadow, shade)

        # white collar
        collar_w = half_top * 1.5
        collar = QPainterPath()
        collar.addEllipse(QPointF(cx, body_top + 1.0 * s),
                          collar_w / 2, 6.0 * s)
        painter.fillPath(collar, QColor("#efeaff"))

        # arms (behind the head, in front of the dress)
        shoulder_y = body_top + 12.0 * s
        hand_l = QPointF(a.hands[0][0] * w, a.hands[0][1] * h)
        hand_r = QPointF(a.hands[1][0] * w, a.hands[1][1] * h)
        sleeve_pen = QPen(QColor(self.DRESS_TOP), 9.0 * s)
        sleeve_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(Qt.PenStyle.NoPen)
        for shoulder_x, hand in ((cx - half_top + 4.0 * s, hand_l),
                                 (cx + half_top - 4.0 * s, hand_r)):
            painter.save()
            painter.setPen(sleeve_pen)
            painter.drawLine(QPointF(shoulder_x, shoulder_y), hand)
            painter.restore()
            palm = QPainterPath()
            palm.addEllipse(hand, 6.5 * s, 6.5 * s)
            painter.fillPath(palm, QColor(self.SKIN))

        # bow under the collar (accent colored)
        bow_y = body_top + 8.0 * s
        for side in (-1.0, 1.0):
            wing = QPainterPath()
            wing.moveTo(cx, bow_y)
            wing.lineTo(cx + side * 9.0 * s, bow_y - 5.0 * s)
            wing.lineTo(cx + side * 9.0 * s, bow_y + 5.0 * s)
            wing.closeSubpath()
            painter.fillPath(wing, accent)
        knot = QPainterPath()
        knot.addEllipse(QPointF(cx, bow_y), 3.2 * s, 3.2 * s)
        painter.fillPath(knot, accent.lighter(140))

        # ------------------------------------------------------------ head
        skin = QPainterPath()
        skin.addEllipse(head, head_r, head_r * 0.98)
        painter.fillPath(skin, QColor(self.SKIN))
        painter.setPen(QPen(self.OUTLINE, 1.2))
        painter.drawPath(skin)

        # ears peeking out
        for side in (-1.0, 1.0):
            ear = QPainterPath()
            ear.addEllipse(QPointF(head.x() + side * head_r * 0.97,
                                   head.y() + head_r * 0.15),
                           4.5 * s, 6.5 * s)
            painter.fillPath(ear, QColor(self.SKIN_SHADE))

        # face shading on the lower cheeks
        cheek_shade = QColor(self.SKIN_SHADE)
        cheek_shade.setAlpha(90)
        cs = QPainterPath()
        cs.addEllipse(QPointF(head.x(), head.y() + head_r * 0.55),
                      head_r * 0.62, head_r * 0.30)
        painter.fillPath(cs, cheek_shade)

        # ---- bangs: hair cap clipped to the head, scalloped fringe
        painter.save()
        clip = QPainterPath()
        clip.addEllipse(head, head_r * 1.02, head_r * 1.0)
        painter.setClipPath(clip)
        cap = QPainterPath()
        cap.addRect(QRectF(head.x() - head_r * 1.2, head.y() - head_r * 1.2,
                           head_r * 2.4, head_r * 0.95))
        fringe_y = head.y() - head_r * 0.25
        painter.fillPath(cap, QColor(self.HAIR_LIGHT))
        for i, frac in enumerate((-0.62, -0.21, 0.21, 0.62)):
            bump = QPainterPath()
            bump.addEllipse(
                QPointF(head.x() + frac * head_r,
                        fringe_y + head_r * (0.16 if i % 2 == 0 else 0.02)),
                head_r * 0.26, head_r * 0.26)
            painter.fillPath(bump, QColor(self.HAIR_LIGHT))
        painter.restore()

        # ahoge (single strand on top) — sways gently
        painter.save()
        painter.translate(head.x(), head.y() - head_r * 0.95)
        painter.rotate(-sway * 10.0)
        ahoge = QPainterPath()
        ahoge.moveTo(0.0, 0.0)
        ahoge.cubicTo(6.0 * s, -12.0 * s, 16.0 * s, -10.0 * s, 20.0 * s, -2.0 * s)
        painter.setPen(QPen(QColor(self.HAIR_LIGHT), 2.6 * s,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(ahoge)
        painter.restore()

        # ribbons where the tails attach
        for side in (-1.0, 1.0):
            ax = head.x() + side * head_r * 0.88
            ay = head.y() - head_r * 0.12
            for dy in (-1.0, 1.0):
                tri = QPainterPath()
                tri.moveTo(ax, ay)
                tri.lineTo(ax + side * 8.0 * s, ay + dy * 5.0 * s)
                tri.lineTo(ax + side * 3.0 * s, ay + dy * 2.0 * s)
                tri.closeSubpath()
                painter.fillPath(tri, accent)
            center = QPainterPath()
            center.addEllipse(QPointF(ax, ay), 3.0 * s, 3.0 * s)
            painter.fillPath(center, accent.lighter(130))

        # ---- face
        look_x, look_y = a.look()
        openness = a.eye_open()
        eye_dx = head_r * 0.42
        eye_dy = head_r * 0.10
        for side in (-1.0, 1.0):
            ex = head.x() + side * eye_dx + look_x * head_r * 0.09
            ey = head.y() + eye_dy + look_y * head_r * 0.12
            ry = head_r * 0.26 * openness
            # eyelash lid line
            if openness > 0.3:
                lash = QPen(QColor(self.EYE), 2.4 * s)
                lash.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(lash)
                painter.drawLine(QPointF(ex - head_r * 0.13,
                                         ey - ry - 1.5 * s),
                                 QPointF(ex + head_r * 0.13,
                                         ey - ry - 1.5 * s))
            iris = QPainterPath()
            iris.addEllipse(QPointF(ex, ey), head_r * 0.115, ry)
            painter.fillPath(iris, QColor(self.EYE))
            if openness > 0.35:
                hl = QPainterPath()
                hl.addEllipse(QPointF(ex - head_r * 0.04, ey - ry * 0.35),
                              head_r * 0.045, head_r * 0.045)
                painter.fillPath(hl, QColor("#ffffff"))
                hl2 = QPainterPath()
                hl2.addEllipse(QPointF(ex + head_r * 0.03, ey + ry * 0.30),
                               head_r * 0.022, head_r * 0.022)
                painter.fillPath(hl2, QColor("#ffffff"))

        # brows
        brow_raise = a.brow_raise()
        brow_y = head.y() - head_r * 0.18 - brow_raise * head_r * 0.10
        tilt = 0.16 if a.state == "ERROR" else 0.03
        brow_pen = QPen(QColor(self.HAIR_DARK), 2.0 * s)
        brow_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(brow_pen)
        for side in (-1.0, 1.0):
            bx = head.x() + side * eye_dx
            painter.drawLine(
                QPointF(bx - head_r * 0.12, brow_y + side * tilt * head_r * 0.22),
                QPointF(bx + head_r * 0.12, brow_y))

        # blush
        blush_a = 52 if a.state != "IDLE" else 32
        for side in (-1.0, 1.0):
            bl = QPainterPath()
            bl.addEllipse(QPointF(head.x() + side * head_r * 0.58,
                                  head.y() + head_r * 0.34),
                          head_r * 0.13, head_r * 0.075)
            color = QColor("#ef8b8b")
            color.setAlpha(blush_a)
            painter.fillPath(bl, color)

        # ---- mouth (driven by live audio amplitude while SPEAKING)
        mo = a.mouth_open()
        mouth_y = head.y() + head_r * 0.48
        mw = head_r * (0.20 + 0.10 * mo)
        mh = max(1.2 * s, head_r * (0.04 + 0.34 * mo))
        if mo < 0.08:
            smile = QPainterPath()
            smile.moveTo(head.x() - mw / 2, mouth_y)
            smile.quadTo(head.x(), mouth_y + head_r * 0.10,
                         head.x() + mw / 2, mouth_y)
            painter.setPen(QPen(QColor("#8a4a5c"), 2.0 * s,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(smile)
        else:
            mp = QPainterPath()
            mp.addRoundedRect(QRectF(head.x() - mw / 2, mouth_y - mh / 2,
                                     mw, mh), mh / 2, mh / 2)
            painter.fillPath(mp, QColor("#5b2733"))
            tongue = QPainterPath()
            tongue.addEllipse(QPointF(head.x(), mouth_y + mh * 0.28),
                              mw * 0.30, mh * 0.30)
            tcol = QColor("#d96a80")
            painter.fillPath(tongue, tcol)

        # ---- state diamond floating above the head
        pulse = 0.5 + 0.5 * math.sin(a.t * 3.0)
        size = (5.0 + 1.5 * pulse) * s
        dy = head.y() - head_r * 1.32 - pulse * 2.0 * s
        diamond = QPainterPath()
        diamond.moveTo(cx, dy - size)
        diamond.lineTo(cx + size, dy)
        diamond.lineTo(cx, dy + size)
        diamond.lineTo(cx - size, dy)
        diamond.closeSubpath()
        glow = QColor(accent_hex)
        glow.setAlpha(90)
        halo = QPainterPath()
        halo.addEllipse(QPointF(cx, dy), size * 1.8, size * 1.8)
        painter.fillPath(halo, glow)
        painter.fillPath(diamond, accent)
