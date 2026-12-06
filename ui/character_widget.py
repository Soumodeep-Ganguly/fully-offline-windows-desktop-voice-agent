"""Animated procedural anime-style characters rendered above the island.

``CharacterAnimator`` is pure logic (no Qt): it holds the agent state and a
smoothed mouth level, and computes per-frame animation parameters (breathing,
blink, sway, gaze, eased hand poses). ``CharacterWidget`` paints those
parameters with QPainter on one 33 ms QTimer — same low-CPU recipe as
FloatingWidget.

Characters are **presets** (``CHARACTER_PRESETS``): palette + hairstyle +
outfit combos painted procedurally, so switching characters needs no model
downloads and stays fully offline. ``render_preview`` paints any preset into
a QImage for the Settings dialog thumbnails.

Window geometry mirrors ui/floating_widget.py: frameless, translucent,
always-on-top Qt.Tool window positioned relative to the island via
``character.offset`` from config.
"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush, QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
    QRadialGradient, QTransform,
)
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
    "IDLE": ((0.245, 0.825), (0.755, 0.825)),       # hands resting by the skirt
    "LISTENING": ((0.245, 0.835), (0.815, 0.325)),  # right hand up to the ear
    "TRANSCRIBING": ((0.245, 0.835), (0.795, 0.365)),
    "THINKING": ((0.225, 0.845), (0.545, 0.430)),   # finger to the chin
    "EXECUTING_TOOL": ((0.295, 0.700), (0.705, 0.700)),  # hands forward
    "SPEAKING": ((0.235, 0.760), (0.765, 0.760)),   # expressive, open
    "ERROR": ((0.265, 0.505), (0.735, 0.505)),      # hands raised, worried
}

# --------------------------------------------------------------- emotions

EMOTIONS = ("neutral", "happy", "sad", "surprised", "curious")

_EMOTION_HINTS: dict[str, tuple[str, ...]] = {
    "surprised": ("wow", "whoa", "oh my", "really?", "unexpected",
                  "surprising", "no way", "guess what"),
    "sad": ("sorry", "unfortunately", "sad", "failed", "couldn't",
            "could not", "can't", "cannot", "unable", "not found",
            "no matching", "that didn't work"),
    "happy": ("great", "awesome", "perfect", "nice", "glad", "happy",
              "congratulation", "welcome", "absolutely", "of course",
              "sure thing", "good news", "success", "done", "it's open",
              "saved", "copied"),
}


def emotion_for_text(text: str) -> str:
    """Cheap keyword read of a spoken sentence -> facial emotion.

    Deliberately dependency-free: no model call, no allocation beyond a
    lower() of one sentence, so it is safe to run per streamed sentence.
    """
    lowered = (text or "").lower()
    for name in ("surprised", "sad", "happy"):
        if any(hint in lowered for hint in _EMOTION_HINTS[name]):
            return name
    return "neutral"


# ------------------------------------------------------------- character
#                                                    presets (the waifus)

SKIN = "#ffe2d0"
SKIN_SHADE = "#f1bca8"
SKIN_DEEP = "#c78a7c"

CHARACTER_PRESETS: dict[str, dict] = {
    "luna": {
        "label": "Luna",
        "style": "twin_tails",
        "hair_dark": "#3a2c50", "hair_light": "#54406e",
        "eye": "#7c5cff", "dress_top": "#463a75", "dress_bot": "#332a57",
    },
    "sakura": {
        "label": "Sakura",
        "style": "long",
        "hair_dark": "#d16a8c", "hair_light": "#f2a3bd",
        "eye": "#e35d7c", "dress_top": "#8c4a5e", "dress_bot": "#6d3548",
    },
    "yuki": {
        "label": "Yuki",
        "style": "long",
        "hair_dark": "#9aa7bd", "hair_light": "#dde6f2",
        "eye": "#57b8ff", "dress_top": "#4a6fa5", "dress_bot": "#31508a",
    },
    "aoi": {
        "label": "Aoi",
        "style": "bob",
        "hair_dark": "#2b4a7a", "hair_light": "#4a7ab5",
        "eye": "#37d0c4", "dress_top": "#2f3b52", "dress_bot": "#20293a",
    },
    "mikan": {
        "label": "Mikan",
        "style": "ponytail",
        "hair_dark": "#b56a2a", "hair_light": "#f0a24f",
        "eye": "#e8a020", "dress_top": "#a05a2c", "dress_bot": "#7c401f",
    },
}

DEFAULT_CHARACTER = "luna"


class CharacterAnimator:
    """State + mouth level + emotion + gaze -> animation parameters. No Qt.

    Everything the painter needs is a pure function of this object, so the
    whole character can be unit-tested without a window or an audio device.
    """

    BLINK_DURATION = 0.15

    def __init__(self) -> None:
        self.state = "IDLE"
        self.t = 0.0                       # seconds since start
        self.state_age = 0.0               # seconds in the current state
        self._mouth_target = 0.0
        self.mouth = 0.0                   # smoothed 0..1
        self._blink_in = random.uniform(2.0, 6.0)   # seconds to next blink
        self._blink_left = 0.0             # >0 while blinking
        self._blink_again = 0.0            # delay before a double blink
        self._double_done = False
        self.hands = HAND_POSES["IDLE"]    # eased toward HAND_POSES[state]
        self.emotion = "neutral"
        self._emotion_left = 0.0           # seconds until it fades back
        self._emotion_w = 0.0              # eased 0..1 intensity
        self._gaze_target = (0.0, 0.0)
        self.gaze_xy = (0.0, 0.0)          # eased cursor gaze
        self._tilt = 0.0                   # eased head tilt, degrees
        # Multiplier on the mouth opening; the Settings slider writes this.
        self.lip_sync_gain = 1.0

    # ------------------------------------------------------------- inputs

    def set_state(self, state: str) -> None:
        if state == self.state:
            return
        self.state = state
        self.state_age = 0.0
        if state != "SPEAKING":
            self._mouth_target = 0.0

    def set_mouth_level(self, level: float) -> None:
        """Raw RMS from the TTS speaker (roughly 0..1)."""
        if self.state != "SPEAKING":
            return
        self._mouth_target = max(
            0.0, min(1.0, float(level) * 4.0 * self.lip_sync_gain))

    def set_emotion(self, emotion: str, seconds: float = 7.0) -> bool:
        """Show an emotion for ``seconds``, then drift back to neutral."""
        if emotion not in EMOTIONS:
            return False
        self.emotion = emotion
        self._emotion_left = 0.0 if emotion == "neutral" else max(0.5, float(seconds))
        if emotion == "neutral":
            self._emotion_w = 0.0
        return True

    def set_gaze(self, x: float, y: float) -> None:
        """Aim the eyes at a point, normalized -1..1 (x right, y down).

        The widget feeds this from the mouse cursor; anything outside the
        range is clamped so the eyes never roll out of their sockets.
        """
        self._gaze_target = (
            max(-1.0, min(1.0, float(x))),
            max(-1.0, min(1.0, float(y))),
        )

    # -------------------------------------------------------------- tick

    def tick(self, dt: float = 0.033) -> None:
        self.t += dt
        self.state_age += dt
        # Decay toward closed even if no zero-level events arrive between
        # sentences, then apply smoothing.
        self._mouth_target *= 0.90
        self.mouth = smooth_level(self.mouth, self._mouth_target)

        self._tick_blink(dt)
        self._tick_emotion(dt)

        # Cursor gaze eases in; the state pose supplies the base direction.
        gx, gy = self._gaze_target
        cx_, cy_ = self.gaze_xy
        self.gaze_xy = (cx_ + (gx - cx_) * 0.18, cy_ + (gy - cy_) * 0.18)

        # Head tilt: a different lean per state, plus a wobble while speaking.
        if self.state == "SPEAKING":
            tilt_target = math.sin(self.t * 2.2) * 3.0
        else:
            tilt_target = {
                "LISTENING": -6.0,          # head cocked, listening
                "TRANSCRIBING": 4.0,
                "THINKING": 7.0,            # tilted up and to the side
                "EXECUTING_TOOL": -3.0,
                "ERROR": 2.0,
            }.get(self.state, 0.0)
        if self.emotion == "curious":
            tilt_target += 7.0 * self._emotion_w
        elif self.emotion == "sad":
            tilt_target -= 5.0 * self._emotion_w
        self._tilt += (tilt_target - self._tilt) * 0.12

        # Ease hands toward this state's pose.
        target_l, target_r = HAND_POSES.get(self.state, HAND_POSES["IDLE"])
        hl, hr = self.hands
        ease = lambda cur, tgt: tuple(c + (n - c) * 0.12 for c, n in zip(cur, tgt))
        self.hands = (ease(hl, target_l), ease(hr, target_r))

    def _tick_blink(self, dt: float) -> None:
        """Blink every few seconds; occasionally twice in a row."""
        if self._blink_left > 0.0:
            self._blink_left -= dt
            if (self._blink_left <= 0.0 and not self._double_done
                    and random.random() < 0.22):
                self._blink_again = 0.09
                self._double_done = True
        elif self._blink_again > 0.0:
            self._blink_again -= dt
            if self._blink_again <= 0.0:
                self._blink_left = self.BLINK_DURATION - 0.01
        else:
            self._blink_in -= dt
            if self._blink_in <= 0.0:
                self._blink_left = self.BLINK_DURATION
                self._blink_in = random.uniform(2.0, 6.0)
                self._double_done = False

    def _tick_emotion(self, dt: float) -> None:
        if self.emotion != "neutral":
            self._emotion_left = max(0.0, self._emotion_left - dt)
        target = 1.0 if self._emotion_left > 0.0 else 0.0
        self._emotion_w = max(0.0, min(1.0, self._emotion_w + (target - self._emotion_w) * 0.08))
        if target == 0.0 and self._emotion_w < 0.01:
            self._emotion_w = 0.0
            self.emotion = "neutral"

    # ------------------------------------------------------------ outputs

    def mouth_open(self) -> float:
        return self.mouth

    def mouth_shape(self) -> float:
        """0..1 vowel variety: 0 = wide/flat, 1 = tall/rounded."""
        if self.state != "SPEAKING":
            return 0.5
        return 0.5 + 0.5 * math.sin(self.t * 7.3)

    def mouth_curve(self) -> float:
        """-1 (frown) .. +1 (big smile) for the closed-mouth shape."""
        weight = self._emotion_w
        # a resting smile reads far friendlier than a flat line
        curve = 0.28
        if self.emotion == "happy":
            curve = 0.28 + 0.72 * weight
        elif self.emotion == "sad":
            curve = 0.28 - 1.1 * weight
        elif self.emotion == "surprised":
            curve = 0.35 * weight
        elif self.emotion == "curious":
            curve = 0.30 * weight
        if self.state == "SPEAKING":
            curve += math.sin(self.t * 3.0) * 0.12
        return max(-1.0, min(1.0, curve))

    def emotion_weight(self) -> float:
        return self._emotion_w

    def happy_eyes(self) -> bool:
        """Closed "^ ^" eyes are the strongest happy cue we can paint."""
        return self.emotion == "happy" and self._emotion_w > 0.55

    def eye_open(self) -> float:
        """0..1 lid opening (blinks squash it briefly)."""
        if self._blink_left <= 0.0:
            return 1.0
        span = self.BLINK_DURATION
        phase = math.sin(math.pi * min(1.0, max(0.0, self._blink_left / span)))
        return max(0.08, 1.0 - 0.92 * phase)

    def breath(self) -> float:
        """Gentle sinusoidal body motion."""
        return math.sin(self.t * 1.8)

    def sway(self) -> float:
        """Slow side-to-side sway, also drives hair swing."""
        return math.sin(self.t * 1.1)

    def head_tilt(self) -> float:
        """Degrees to rotate the head by — lean plus a speaking nod."""
        nod = 0.0
        if self.state == "SPEAKING":
            nod = math.sin(self.t * 6.0) * 2.4 * self.mouth
        return self._tilt + nod

    def head_bob(self) -> float:
        """Vertical head offset in unscaled pixels, so speech has weight."""
        bob = math.sin(self.t * 1.8) * 0.9
        if self.state == "SPEAKING":
            bob += math.sin(self.t * 5.0) * 1.6 * self.mouth
        return bob

    def look(self) -> tuple[float, float]:
        """Gaze offset (-1..1, x right / y down): state pose + cursor."""
        table = {
            "LISTENING": (0.0, 0.25),          # attentive, slightly down
            "TRANSCRIBING": (0.35, -0.4),
            "THINKING": (0.5, -0.55),          # eyes up-side "thinking"
            "EXECUTING_TOOL": (0.3, 0.0),
            "ERROR": (0.0, 0.1),
        }
        base_x, base_y = table.get(self.state, (0.0, 0.0))
        gx, gy = self.gaze_xy
        return (max(-1.0, min(1.0, base_x + gx * 0.65)),
                max(-1.0, min(1.0, base_y + gy * 0.65)))

    def brow_raise(self) -> float:
        """>0 surprised/thinking, <0 worried."""
        base = {"THINKING": 0.5, "EXECUTING_TOOL": 0.7,
                "ERROR": -0.6}.get(self.state, 0.0)
        base += {"surprised": 1.0, "sad": -0.35, "happy": 0.15,
                 "curious": 0.45}.get(self.emotion, 0.0) * self._emotion_w
        return base

    def blush(self) -> float:
        """0..1 cheek redness — emotions make it visible."""
        level = 0.35 if self.state != "IDLE" else 0.15
        if self.emotion == "happy":
            level += 0.55 * self._emotion_w
        elif self.emotion == "sad":
            level -= 0.10 * self._emotion_w
        return max(0.0, min(1.0, level))


# ---------------------------------------------------------------- painting
# Anime-bust brushwork, authored in a 140x200 unit space and multiplied by
# ``s`` so one design survives every scale. Everything is layered back to
# front: back hair -> tails -> body and arms -> neck -> head group (face,
# expression, side locks, fringe, ahoge, ribbons). Nothing is outlined in
# black: hair and skin are inked with deep tints of their own colour, which is
# what separates an illustration from a flat cartoon sticker.

LASH_DARK = "#241a2e"

# The fringe's lower edge as (x, y) points in head radii. Shallow, uneven
# notches: deep zig-zags read as crystal shards, not as hair.
_FRINGE_EDGE = (
    (-1.10, 0.10), (-0.94, -0.28), (-0.72, -0.44), (-0.50, -0.22),
    (-0.24, -0.46), (0.02, -0.24), (0.26, -0.48), (0.50, -0.24),
    (0.72, -0.46), (0.94, -0.26), (1.10, 0.08),
)


def _qc(value, alpha=255):
    """Hex/named colour -> QColor with an alpha applied (clamped)."""
    color = QColor(value)
    color.setAlpha(max(0, min(255, int(alpha))))
    return color


def _mix(a, b, t):
    """Linear colour blend; ``t`` 0 returns a, 1 returns b."""
    ca, cb = QColor(a), QColor(b)
    return QColor(
        int(ca.red() + (cb.red() - ca.red()) * t),
        int(ca.green() + (cb.green() - ca.green()) * t),
        int(ca.blue() + (cb.blue() - ca.blue()) * t),
    )


def _hair_line(preset):
    """Ink for the hair: the hair's own dark tone pushed down, not black."""
    return _mix(preset["hair_dark"], "#140f1c", 0.45)


# ------------------------------------------------------------------ shapes

def _face_path(cx, cy, rx, ry):
    """Anime face: high cheekbones tapering to a small chin, round cranium."""
    face = QPainterPath()
    face.moveTo(cx - rx * 0.94, cy - ry * 0.18)
    face.cubicTo(cx - rx * 0.96, cy - ry * 0.66,
                 cx - rx * 0.60, cy - ry * 0.97,
                 cx, cy - ry * 0.97)
    face.cubicTo(cx + rx * 0.60, cy - ry * 0.97,
                 cx + rx * 0.96, cy - ry * 0.66,
                 cx + rx * 0.94, cy - ry * 0.18)
    face.cubicTo(cx + rx * 0.92, cy + ry * 0.22,
                 cx + rx * 0.64, cy + ry * 0.56,
                 cx + rx * 0.28, cy + ry * 0.80)
    face.cubicTo(cx + rx * 0.12, cy + ry * 0.93,
                 cx - rx * 0.12, cy + ry * 0.93,
                 cx - rx * 0.28, cy + ry * 0.80)
    face.cubicTo(cx - rx * 0.64, cy + ry * 0.56,
                 cx - rx * 0.92, cy + ry * 0.22,
                 cx - rx * 0.94, cy - ry * 0.18)
    face.closeSubpath()
    return face


def _fringe_path(cx, hy, rx, ry):
    """One smooth sweep of hair across the forehead, shallow-notched along
    its lower edge and closing over the crown."""
    path = QPainterPath()
    x0, y0 = _FRINGE_EDGE[0]
    path.moveTo(cx + x0 * rx, hy + y0 * ry)
    prev_x, prev_y = x0, y0
    for x, y in _FRINGE_EDGE[1:]:
        path.quadTo(cx + (prev_x + x) * 0.5 * rx, hy + (y - 0.07) * ry,
                    cx + x * rx, hy + y * ry)
        prev_x, prev_y = x, y
    path.cubicTo(cx + 1.12 * rx, hy - 0.74 * ry,
                 cx + 0.78 * rx, hy - 1.10 * ry,
                 cx, hy - 1.10 * ry)
    path.cubicTo(cx - 0.78 * rx, hy - 1.10 * ry,
                 cx - 1.12 * rx, hy - 0.74 * ry,
                 cx + x0 * rx, hy + y0 * ry)
    path.closeSubpath()
    return path


def _lock_path(root, tip, width_root, width_tip, bulge):
    """A tapered hair lock between two points, bulging sideways."""
    dx, dy = tip.x() - root.x(), tip.y() - root.y()
    length = math.hypot(dx, dy) or 1.0
    angle = math.degrees(math.atan2(dy, dx)) - 90.0
    path = QPainterPath()
    path.moveTo(-width_root * 0.5, 0.0)
    path.cubicTo(-width_root * 0.44 + bulge, length * 0.30,
                 -width_tip * 0.52 + bulge * 0.75, length * 0.74,
                 0.0, length)
    path.cubicTo(width_tip * 0.52 + bulge * 0.75, length * 0.74,
                 width_root * 0.44 + bulge, length * 0.30,
                 width_root * 0.5, 0.0)
    path.closeSubpath()
    return path, angle, length


def _hair_lock(painter, root, tip, width_root, width_tip, bulge,
               top, bottom, s, ink=None, highlight=True):
    """Draw one tapered lock with its own shading and highlight streak."""
    path, angle, length = _lock_path(root, tip, width_root, width_tip, bulge)
    painter.save()
    painter.translate(root)
    painter.rotate(angle)
    grad = QLinearGradient(-width_root * 0.5, 0.0, width_root * 0.5, length)
    grad.setColorAt(0.0, QColor(top))
    grad.setColorAt(0.60, _mix(top, bottom, 0.45))
    grad.setColorAt(1.0, QColor(bottom))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.fillPath(path, QBrush(grad))
    if highlight:
        painter.setPen(QPen(_qc(QColor(top).lighter(160).name(), 90),
                            max(0.8, 1.0 * s), Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        streak = QPainterPath()
        streak.moveTo(-width_root * 0.10, length * 0.12)
        streak.quadTo(bulge * 0.55 - width_root * 0.04, length * 0.48,
                      bulge * 0.85 - width_tip * 0.10, length * 0.86)
        painter.drawPath(streak)
    if ink is not None:
        painter.setPen(ink)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
    painter.restore()


# --------------------------------------------------------------- hair mass

def _hair_fall_bottom(style, hy, ry, h):
    return {"long": h + ry * 0.30,
            "twin_tails": hy + ry * 1.75,
            "bob": hy + ry * 0.62,
            "ponytail": hy + ry * 1.95}[style]


def _hair_mass(style, cx, hy, rx, ry, h):
    """Skull plus the fall of hair behind the body."""
    bottom = _hair_fall_bottom(style, hy, ry, h)
    mass = QPainterPath()
    # Hair sits *around* the skull, never as a tight cap: the extra volume is
    # what stops the head reading as a helmet.
    mass.addEllipse(QPointF(cx, hy - ry * 0.10), rx * 1.10, ry * 1.06)
    fall = QPainterPath()
    fall.moveTo(cx - rx * 1.02, hy - ry * 0.34)
    fall.cubicTo(cx - rx * 1.24, hy + (bottom - hy) * 0.30,
                 cx - rx * 1.16, bottom - ry * 0.52,
                 cx - rx * 0.70, bottom)
    fall.quadTo(cx, bottom + ry * 0.16, cx + rx * 0.70, bottom)
    fall.cubicTo(cx + rx * 1.16, bottom - ry * 0.52,
                 cx + rx * 1.24, hy + (bottom - hy) * 0.30,
                 cx + rx * 1.02, hy - ry * 0.34)
    fall.closeSubpath()
    return mass.united(fall).simplified(), bottom


def _paint_hair_back(painter, preset, style, cx, hy, rx, ry, s, h):
    """Skull mass plus the fall of hair behind the body."""
    light = QColor(preset["hair_light"])
    dark = QColor(preset["hair_dark"])
    ink = QPen(_qc(_hair_line(preset), 185), max(0.9, 1.0 * s))
    ink.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

    mass, bottom = _hair_mass(style, cx, hy, rx, ry, h)
    grad = QLinearGradient(0.0, hy - ry * 1.10, 0.0, bottom)
    grad.setColorAt(0.0, light.lighter(112))
    grad.setColorAt(0.35, light)
    grad.setColorAt(0.72, _mix(light, dark, 0.55))
    grad.setColorAt(1.0, dark)
    painter.fillPath(mass, QBrush(grad))
    painter.setPen(ink)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(mass)

    painter.save()
    painter.setClipPath(mass)
    # Volume: the sides of the fall sit in shadow, the crown catches light.
    side_shade = QLinearGradient(cx - rx * 1.30, 0.0, cx + rx * 1.30, 0.0)
    side_shade.setColorAt(0.0, _qc(dark.darker(160).name(), 120))
    side_shade.setColorAt(0.26, _qc(dark.darker(160).name(), 0))
    side_shade.setColorAt(0.74, _qc(dark.darker(160).name(), 0))
    side_shade.setColorAt(1.0, _qc(dark.darker(160).name(), 120))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(side_shade))
    painter.drawRect(QRectF(cx - rx * 1.4, hy - ry * 1.2,
                            rx * 2.8, bottom - hy + ry * 2.4))
    # strand separation
    painter.setPen(QPen(_qc(dark.darker(125).name(), 85),
                        max(0.7, 0.8 * s), Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for frac, drop in ((-0.92, 0.86), (-0.62, 1.0), (-0.30, 1.06),
                       (0.02, 1.02), (0.38, 0.98), (0.70, 0.90),
                       (0.96, 0.80)):
        path = QPainterPath()
        path.moveTo(cx + frac * rx * 0.42, hy - ry * 0.72)
        path.cubicTo(cx + frac * rx * 1.02, hy + ry * 0.10,
                     cx + frac * rx * 0.88, hy + ry * drop * 0.85,
                     cx + frac * rx * 1.04, hy + ry * drop * 1.30)
        painter.drawPath(path)
    painter.restore()

    # sheen across the crown: the single strongest "drawn hair" cue
    painter.save()
    crown = QPainterPath()
    crown.addEllipse(QPointF(cx, hy - ry * 0.34), rx * 1.00, ry * 0.72)
    painter.setClipPath(crown)
    sheen = QLinearGradient(0.0, hy - ry * 0.98, 0.0, hy + ry * 0.10)
    sheen.setColorAt(0.0, _qc("#ffffff", 0))
    sheen.setColorAt(0.42, _qc("#ffffff", 78))
    sheen.setColorAt(0.62, _qc("#ffffff", 40))
    sheen.setColorAt(1.0, _qc("#ffffff", 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(sheen))
    painter.drawEllipse(QPointF(cx, hy - ry * 0.46), rx * 0.94, ry * 0.34)
    painter.restore()


def _paint_tails(painter, preset, style, cx, hy, rx, ry, s, sway, breath):
    """Twin tails / side ponytail / long drape, swinging with the body."""
    if style == "bob":
        return
    light = QColor(preset["hair_light"])
    dark = QColor(preset["hair_dark"])
    ink = QPen(_qc(_hair_line(preset), 165), max(0.8, 0.9 * s))
    ink.setJoinStyle(Qt.PenJoinStyle.RoundJoin)

    def tail(root, tip, w_root, w_tip, bulge):
        _hair_lock(painter, root, tip, w_root, w_tip, bulge,
                   light, dark, s, ink=ink)

    if style == "twin_tails":
        for side in (-1.0, 1.0):
            root = QPointF(cx + side * rx * 0.92, hy - ry * 0.30)
            tip = QPointF(cx + side * (rx * 1.44 + sway * 2.4 * s),
                          hy + ry * (2.02 + breath * 0.02))
            tail(root, tip, rx * 0.72, rx * 0.14,
                 side * (9.0 * s + sway * 3.4 * s))
            # inner lock gives the tail body instead of one flat blade
            inner_root = QPointF(cx + side * rx * 1.08, hy - ry * 0.02)
            inner_tip = QPointF(cx + side * (rx * 1.20 + sway * 2.6 * s),
                                hy + ry * 1.66)
            tail(inner_root, inner_tip, rx * 0.40, rx * 0.09,
                 side * (14.0 * s + sway * 3.6 * s))
    elif style == "ponytail":
        root = QPointF(cx + rx * 0.94, hy - ry * 0.62)
        tip = QPointF(cx + (rx * 1.46 + sway * 3.0 * s),
                      hy + ry * (2.10 + breath * 0.03))
        tail(root, tip, rx * 0.66, rx * 0.18, 16.0 * s + sway * 4.0 * s)
    else:  # long
        for side in (-1.0, 1.0):
            root = QPointF(cx + side * rx * 0.98, hy + ry * 0.08)
            tip = QPointF(cx + side * (rx * 1.22 + sway * 2.0 * s),
                          hy + ry * (1.80 + breath * 0.02))
            tail(root, tip, rx * 0.50, rx * 0.14, side * (5.0 * s + sway * 2.5 * s))


# -------------------------------------------------------------- expression

def _eye_shape(hw, hh, side):
    """Almond eye: inner corner low, outer corner lifted and pointed."""
    inner = -side * hw * 0.98
    outer = side * hw * 1.06
    shape = QPainterPath()
    shape.moveTo(inner, hh * 0.14)
    shape.cubicTo(-side * hw * 0.74, -hh * 1.16,
                  side * hw * 0.52, -hh * 1.20,
                  outer, -hh * 0.52)
    shape.cubicTo(side * hw * 0.80, hh * 0.62,
                  -side * hw * 0.40, hh * 0.98,
                  inner, hh * 0.14)
    shape.closeSubpath()
    return shape


def _draw_eye(painter, ex, ey, hw, hh, eye_color, look_x, look_y,
              openness, side, s, lash, happy=False, sleepy=0.0):
    """One large anime eye with a layered iris and a heavy lash line."""
    painter.save()
    painter.translate(ex, ey)
    blink = max(0.05, min(1.0, openness)) * (1.0 - 0.22 * sleepy)
    painter.scale(1.0, blink)
    no_pen = Qt.PenStyle.NoPen
    no_brush = Qt.BrushStyle.NoBrush

    if happy:
        # "^^" eyes: the clearest joy cue at widget size
        pen = QPen(QColor(lash), max(2.4, 3.0 * s), Qt.PenStyle.SolidLine,
                   Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(no_brush)
        arc = QPainterPath()
        arc.moveTo(-hw * 1.02, hh * 0.40)
        arc.quadTo(0.0, -hh * 1.30, hw * 1.02, hh * 0.40)
        painter.drawPath(arc)
        painter.restore()
        return

    shape = _eye_shape(hw, hh, side)
    base = QColor(eye_color)

    # ---- sclera + iris, clipped to the eye opening
    painter.save()
    painter.setClipPath(shape)
    sclera = QLinearGradient(0.0, -hh, 0.0, hh)
    sclera.setColorAt(0.0, _qc("#b9a6bb", 245))     # lid shadow
    sclera.setColorAt(0.35, QColor("#fbf5f8"))
    sclera.setColorAt(1.0, QColor("#f0e6ec"))
    painter.setPen(no_pen)
    painter.setBrush(QBrush(sclera))
    painter.drawPath(shape)

    ix = look_x * hw * 0.24
    iy = -hh * 0.04 + look_y * hh * 0.14
    ir_w = min(hw * 1.02, hh * 1.30)
    ir_h = ir_w * 1.02

    # iris body: dark at the top, lit from below — the anime "inner glow"
    iris = QLinearGradient(0.0, iy - ir_h, 0.0, iy + ir_h)
    iris.setColorAt(0.0, base.darker(215))
    iris.setColorAt(0.30, base.darker(135))
    iris.setColorAt(0.62, base)
    iris.setColorAt(1.0, base.lighter(175))
    painter.setBrush(QBrush(iris))
    painter.setPen(no_pen)
    painter.drawEllipse(QPointF(ix, iy), ir_w, ir_h)

    # limbal ring without a painted outline: a soft radial darkening
    ring = QRadialGradient(QPointF(ix, iy), ir_w * 1.02)
    ring.setColorAt(0.0, _qc(base.darker(220).name(), 0))
    ring.setColorAt(0.72, _qc(base.darker(220).name(), 0))
    ring.setColorAt(0.94, _qc(base.darker(220).name(), 120))
    ring.setColorAt(1.0, _qc(base.darker(240).name(), 165))
    painter.setBrush(QBrush(ring))
    painter.drawEllipse(QPointF(ix, iy), ir_w, ir_h)

    # pupil, soft-edged
    pupil = QRadialGradient(QPointF(ix, iy - ir_h * 0.04), ir_w * 0.56)
    pupil.setColorAt(0.0, QColor("#160f1e"))
    pupil.setColorAt(0.70, QColor("#160f1e"))
    pupil.setColorAt(1.0, _qc("#160f1e", 0))
    painter.setBrush(QBrush(pupil))
    painter.drawEllipse(QPointF(ix, iy - ir_h * 0.02),
                        ir_w * 0.52, ir_h * 0.54)

    # glow pooled at the bottom of the iris
    halo = QRadialGradient(QPointF(ix, iy + ir_h * 0.46), ir_w * 0.80)
    halo.setColorAt(0.0, _qc(base.lighter(210).name(), 170))
    halo.setColorAt(1.0, _qc(base.lighter(210).name(), 0))
    painter.setBrush(QBrush(halo))
    painter.drawEllipse(QPointF(ix, iy + ir_h * 0.46), ir_w * 0.82, ir_h * 0.60)

    # highlights
    painter.setBrush(_qc("#ffffff", 245))
    painter.drawEllipse(QPointF(ix - ir_w * 0.36, iy - ir_h * 0.40),
                        ir_w * 0.30, ir_h * 0.26)
    painter.setBrush(_qc("#ffffff", 190))
    painter.drawEllipse(QPointF(ix + ir_w * 0.40, iy + ir_h * 0.42),
                        ir_w * 0.14, ir_h * 0.11)
    painter.setBrush(_qc("#ffffff", 110))
    painter.drawEllipse(QPointF(ix + ir_w * 0.14, iy - ir_h * 0.68),
                        ir_w * 0.09, ir_h * 0.06)

    # lid shadow across the top of the eyeball
    lid = QLinearGradient(0.0, -hh * 1.10, 0.0, -hh * 0.10)
    lid.setColorAt(0.0, _qc(lash, 120))
    lid.setColorAt(1.0, _qc(lash, 0))
    painter.setBrush(QBrush(lid))
    painter.drawRect(QRectF(-hw * 1.2, -hh * 1.2, hw * 2.4, hh * 1.2))

    # warm shadow in the inner corner
    corner = QRadialGradient(QPointF(-side * hw * 0.95, hh * 0.10),
                             hw * 0.52)
    corner.setColorAt(0.0, _qc("#bf7f8c", 125))
    corner.setColorAt(1.0, _qc("#bf7f8c", 0))
    painter.setBrush(QBrush(corner))
    painter.drawEllipse(QPointF(-side * hw * 0.95, hh * 0.10),
                        hw * 0.52, hh * 0.52)

    # lower lid line, inside the clip so it never leaks onto the cheek
    painter.setPen(QPen(_qc(lash, 105), max(0.7, 0.8 * s),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    lid_line = QPainterPath()
    lid_line.moveTo(-side * hw * 0.42, hh * 1.00)
    lid_line.quadTo(0.0, hh * 1.08, side * hw * 0.92, hh * 0.50)
    painter.drawPath(lid_line)
    painter.restore()

    # ---- upper lash: a tapered band that flicks past the outer corner
    lash_band = QPainterPath()
    lash_band.moveTo(-side * hw * 1.00, hh * 0.10)
    lash_band.cubicTo(-side * hw * 0.72, -hh * 1.34,
                      side * hw * 0.50, -hh * 1.30,
                      side * hw * 1.18, -hh * 0.50)
    lash_band.cubicTo(side * hw * 0.70, -hh * 0.96,
                      -side * hw * 0.36, -hh * 1.04,
                      -side * hw * 1.00, hh * 0.10)
    lash_band.closeSubpath()
    painter.setPen(no_pen)
    painter.fillPath(lash_band, QColor(lash))
    flick = QPainterPath()
    flick.moveTo(side * hw * 1.00, -hh * 0.58)
    flick.lineTo(side * hw * 1.42, -hh * 0.98)
    flick.lineTo(side * hw * 0.90, -hh * 0.25)
    flick.closeSubpath()
    painter.fillPath(flick, QColor(lash))
    for ox, oy, tx, ty in ((0.98, -0.28, 1.20, -0.52),
                           (0.92, -0.04, 1.14, -0.20),
                           (0.80, 0.16, 0.98, 0.08)):
        spike = QPainterPath()
        spike.moveTo(side * hw * ox, hh * oy)
        spike.lineTo(side * hw * tx, hh * ty)
        spike.lineTo(side * hw * (ox - 0.12), hh * (oy + 0.14))
        spike.closeSubpath()
        painter.fillPath(spike, QColor(lash))

    # crease above the lid, thin and faint
    painter.setPen(QPen(_qc(lash, 62), max(0.8, 0.9 * s),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    crease = QPainterPath()
    crease.moveTo(-side * hw * 0.40, -hh * 1.34)
    crease.quadTo(side * hw * 0.38, -hh * 1.62,
                  side * hw * 1.04, -hh * 0.96)
    painter.drawPath(crease)
    painter.restore()


def _draw_brows(painter, a, cx, hy, rx, ry, s, side, lash):
    raise_v = a.brow_raise()
    weight = a.emotion_weight()
    brow_y = hy - ry * 0.17 - raise_v * ry * 0.06
    tilt = 0.08
    if a.emotion == "sad":
        tilt = -0.34 * weight
    elif a.emotion == "surprised":
        tilt = 0.0
    elif a.emotion == "curious":
        tilt = 0.20 * weight
    if a.state == "ERROR":
        tilt = 0.16
    bx = cx + side * rx * 0.40
    half = rx * 0.21
    outer_x = bx - side * half
    inner_x = bx + side * half
    outer_y = brow_y + tilt * ry * 0.09
    inner_y = brow_y - ry * 0.012 - tilt * ry * 0.02
    mid_y = brow_y - ry * 0.045
    thick = max(0.7, 1.0 * s)
    brow = QPainterPath()
    brow.moveTo(outer_x, outer_y)
    brow.cubicTo(bx - side * half * 0.3, mid_y,
                 bx + side * half * 0.25, mid_y - ry * 0.008,
                 inner_x, inner_y)
    brow.cubicTo(bx + side * half * 0.25, mid_y - ry * 0.008 + thick,
                 bx - side * half * 0.3, mid_y + thick * 0.7,
                 outer_x, outer_y)
    brow.closeSubpath()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.fillPath(brow, _qc(QColor(lash).darker(108).name(), 185))


def _draw_mouth(painter, a, cx, my, rx, ry, s):
    mo, curve, shape = a.mouth_open(), a.mouth_curve(), a.mouth_shape()
    mw = rx * (0.125 + 0.06 * mo) * (0.92 + 0.16 * shape)
    mh = max(1.3 * s, ry * (0.045 + 0.24 * mo))

    if mo < 0.08:
        # closed: a single soft line, lifted at the corners by the emotion
        lift = ry * 0.05 * max(0.0, curve)
        smile = QPainterPath()
        smile.moveTo(cx - mw, my - lift * 0.5)
        smile.quadTo(cx, my + ry * 0.10 * curve, cx + mw, my - lift * 0.5)
        painter.setPen(QPen(_qc("#9d4a5e", 235), max(1.3, 1.7 * s),
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(smile)
        # soft lower lip: a pale highlight, not a second stroke
        pad = QPainterPath()
        pad.moveTo(cx - mw * 0.55, my + ry * 0.026)
        pad.quadTo(cx, my + ry * 0.070 + ry * 0.04 * curve,
                   cx + mw * 0.55, my + ry * 0.026)
        painter.setPen(QPen(_qc("#f7b6ba", 150), max(0.9, 1.1 * s),
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(pad)
        return

    mouth = QPainterPath()
    mouth.addRoundedRect(QRectF(cx - mw * 0.52, my - mh * 0.55,
                                mw * 1.04, mh * 1.10),
                         mh * 0.52, mh * 0.52)
    painter.setPen(Qt.PenStyle.NoPen)
    outer = QLinearGradient(0.0, my - mh, 0.0, my + mh)
    outer.setColorAt(0.0, QColor("#4a1a27"))
    outer.setColorAt(1.0, QColor("#73273a"))
    painter.fillPath(mouth, QBrush(outer))
    # tongue sits low in the opening
    tongue = QPainterPath()
    tongue.addEllipse(QPointF(cx, my + mh * 0.42), mw * 0.30, mh * 0.30)
    painter.fillPath(tongue, QColor("#c2586d"))
    # upper teeth hint keeps the opening from reading as a black blob
    teeth = QPainterPath()
    teeth.addRoundedRect(QRectF(cx - mw * 0.44, my - mh * 0.52,
                                mw * 0.88, mh * 0.22),
                         mh * 0.10, mh * 0.10)
    painter.fillPath(teeth, _qc("#fff4f2", 210))


# ------------------------------------------------------------------- head

def _paint_ear(painter, cx, hy, rx, ry, s, side, line):
    ear = QPainterPath()
    ear.addEllipse(QPointF(cx + side * rx * 0.92, hy + ry * 0.10),
                   rx * 0.16, ry * 0.20)
    painter.fillPath(ear, QColor(SKIN))
    painter.setPen(QPen(_qc(line, 95), max(0.7, 0.8 * s)))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(ear)
    inner = QPainterPath()
    inner.addEllipse(QPointF(cx + side * rx * 0.93, hy + ry * 0.13),
                     rx * 0.06, ry * 0.09)
    painter.fillPath(inner, QColor(SKIN_SHADE))


def _paint_head(painter, a, preset, cx, hy, rx, ry, s, style, accent, h):
    line = _hair_line(preset)
    lash = preset.get("lash", LASH_DARK)
    no_pen = Qt.PenStyle.NoPen
    no_brush = Qt.BrushStyle.NoBrush
    sway = a.sway()

    for side in (-1.0, 1.0):
        _paint_ear(painter, cx, hy, rx, ry, s, side, line)

    # ---- face: warm gradient with a jaw shadow and a rim light
    face = _face_path(cx, hy, rx, ry)
    skin = QLinearGradient(0.0, hy - ry, 0.0, hy + ry)
    skin.setColorAt(0.0, QColor(SKIN).lighter(103))
    skin.setColorAt(0.62, QColor(SKIN))
    skin.setColorAt(1.0, QColor(SKIN_SHADE).lighter(104))
    painter.fillPath(face, QBrush(skin))
    painter.setPen(QPen(_qc("#b97e73", 120), max(0.8, 0.95 * s)))
    painter.setBrush(no_brush)
    painter.drawPath(face)

    painter.save()
    painter.setClipPath(face)
    jaw = QRadialGradient(QPointF(cx, hy + ry * 0.92), rx * 0.92)
    jaw.setColorAt(0.0, _qc(SKIN_DEEP, 70))
    jaw.setColorAt(1.0, _qc(SKIN_DEEP, 0))
    painter.setPen(no_pen)
    painter.setBrush(QBrush(jaw))
    painter.drawEllipse(QPointF(cx, hy + ry * 0.92), rx * 0.96, ry * 0.56)
    rim = QRadialGradient(QPointF(cx, hy + ry * 0.04), rx * 1.12)
    rim.setColorAt(0.58, _qc(SKIN_DEEP, 0))
    rim.setColorAt(1.0, _qc(SKIN_DEEP, 62))
    painter.setBrush(QBrush(rim))
    painter.drawPath(face)
    # fringe shadow on the forehead, hugging its actual edge
    forehead = QLinearGradient(0.0, hy - ry * 0.95, 0.0, hy - ry * 0.35)
    forehead.setColorAt(0.0, _qc(SKIN_DEEP, 92))
    forehead.setColorAt(1.0, _qc(SKIN_DEEP, 0))
    painter.setBrush(QBrush(forehead))
    painter.drawRect(QRectF(cx - rx, hy - ry, rx * 2.0, ry * 0.9))
    # a soft band just under the hair edge stops the cut looking pasted on
    band = _fringe_path(cx, hy + ry * 0.02, rx, ry).subtracted(
        _fringe_path(cx, hy - ry * 0.14, rx, ry))
    painter.setBrush(_qc(SKIN_DEEP, 46))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawPath(band)
    # blush
    blush_a = int(24 + 54 * a.blush())
    for side in (-1.0, 1.0):
        cheek = QRadialGradient(
            QPointF(cx + side * rx * 0.62, hy + ry * 0.36), rx * 0.28)
        cheek.setColorAt(0.0, _qc("#f28b9b", blush_a))
        cheek.setColorAt(1.0, _qc("#f28b9b", 0))
        painter.setBrush(QBrush(cheek))
        painter.drawEllipse(QPointF(cx + side * rx * 0.62, hy + ry * 0.36),
                            rx * 0.28, ry * 0.14)
    painter.restore()

    # ---- eyes
    look_x, look_y = a.look()
    openness = a.eye_open()
    sleepy = a.emotion_weight() if a.emotion == "sad" else 0.0
    happy = a.happy_eyes()
    eye_dx = rx * 0.355
    eye_y = hy + ry * 0.13
    hw, hh = rx * 0.265, ry * 0.185
    for side in (-1.0, 1.0):
        _draw_eye(painter, cx + side * eye_dx,
                  eye_y + look_y * ry * 0.07,
                  hw, hh, preset["eye"], look_x, look_y,
                  openness, side, s, lash, happy, sleepy)
        _draw_brows(painter, a, cx, hy, rx, ry, s, side, lash)

    # ---- nose: a shadow tick and a pin light, never a drawn triangle
    nose_y = hy + ry * 0.34
    tip = QPainterPath()
    tip.moveTo(cx - 0.5 * s, nose_y + 2.4 * s)
    tip.quadTo(cx + 1.6 * s, nose_y - 0.6 * s,
               cx + 2.6 * s, nose_y + 2.0 * s)
    tip.quadTo(cx + 1.0 * s, nose_y + 1.5 * s,
               cx - 0.5 * s, nose_y + 2.4 * s)
    painter.setPen(no_pen)
    painter.fillPath(tip, _qc(SKIN_DEEP, 105))
    painter.setBrush(_qc("#ffffff", 110))
    painter.drawEllipse(QPointF(cx + 0.5 * s, nose_y - 1.2 * s),
                        0.9 * s, 0.8 * s)

    _draw_mouth(painter, a, cx, hy + ry * 0.56, rx, ry, s)

    # ---- two thin strands falling over the cheeks. The face-framing mass
    # comes from the back hair; these only add movement.
    for side, length in ((-1.0, 1.00), (1.0, 0.86)):
        root = QPointF(cx + side * rx * 0.90, hy - ry * 0.18)
        tip = QPointF(cx + side * (rx * 0.84 + sway * 1.2 * s),
                      hy + ry * (0.86 * length))
        _hair_lock(painter, root, tip, rx * 0.19, rx * 0.02,
                   side * (-rx * 0.05 + sway * 0.3 * s),
                   QColor(preset["hair_light"]).darker(102).name(),
                   preset["hair_dark"], s,
                   ink=QPen(_qc(line, 110), max(0.6, 0.7 * s)),
                   highlight=False)



    # ---- scalp behind the fringe, so no skin shows through the parting
    scalp = QPainterPath()
    scalp.addEllipse(QPointF(cx, hy - ry * 0.08), rx * 1.00, ry * 0.98)
    painter.save()
    painter.setClipRect(QRectF(cx - rx * 1.1, hy - ry * 1.2,
                               rx * 2.2, ry * 0.94))
    scalp_grad = QLinearGradient(0.0, hy - ry * 1.02, 0.0, hy - ry * 0.16)
    scalp_grad.setColorAt(0.0, QColor(preset["hair_light"]).lighter(116))
    scalp_grad.setColorAt(1.0, QColor(preset["hair_dark"]).lighter(104))
    painter.fillPath(scalp, QBrush(scalp_grad))
    painter.restore()

    # ---- the fringe: one sweep, shaded like hair rather than cut from paper
    fringe = _fringe_path(cx, hy, rx, ry)
    fringe_grad = QLinearGradient(0.0, hy - ry * 1.04, 0.0, hy - ry * 0.22)
    fringe_grad.setColorAt(0.0, QColor(preset["hair_light"]).lighter(120))
    fringe_grad.setColorAt(0.50, QColor(preset["hair_light"]))
    fringe_grad.setColorAt(1.0, QColor(preset["hair_dark"]).lighter(104))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.fillPath(fringe, QBrush(fringe_grad))

    painter.save()
    painter.setClipPath(fringe)
    # bright band across the crown, then a soft shadow under the hairline
    sheen = QLinearGradient(0.0, hy - ry * 1.06, 0.0, hy - ry * 0.44)
    sheen.setColorAt(0.0, _qc("#ffffff", 0))
    sheen.setColorAt(0.52, _qc("#ffffff", 88))
    sheen.setColorAt(1.0, _qc("#ffffff", 0))
    painter.setBrush(QBrush(sheen))
    painter.drawEllipse(QPointF(cx, hy - ry * 0.74), rx * 1.00, ry * 0.30)
    under = QLinearGradient(0.0, hy - ry * 0.62, 0.0, hy - ry * 0.24)
    under.setColorAt(0.0, _qc(preset["hair_dark"], 0))
    under.setColorAt(1.0, _qc(preset["hair_dark"], 120))
    painter.setBrush(QBrush(under))
    painter.drawRect(QRectF(cx - rx * 1.1, hy - ry * 0.62, rx * 2.2, ry * 0.42))
    # a few soft strands that follow the sweep (no radial sunbeams)
    painter.setPen(QPen(_qc(QColor(preset["hair_dark"]).darker(140).name(), 38),
                        max(0.6, 0.7 * s), Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    for frac in (-0.52, 0.06, 0.58):
        strand = QPainterPath()
        strand.moveTo(cx + frac * rx * 0.86, hy - ry * 1.02)
        strand.cubicTo(cx + frac * rx * 0.94, hy - ry * 0.78,
                       cx + frac * rx * 0.99, hy - ry * 0.56,
                       cx + frac * rx * 1.01, hy - ry * 0.30)
        painter.drawPath(strand)
    painter.restore()
    painter.setPen(QPen(_qc(line, 90), max(0.5, 0.6 * s)))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(fringe)

    # ---- ahoge: two strands of hair standing up, drawn tapered
    painter.save()
    painter.translate(cx + 3.0 * s, hy - ry * 0.86)
    painter.rotate(-sway * 10.0)
    _hair_lock(painter, QPointF(0.0, 0.0), QPointF(15.0 * s, -17.0 * s),
               5.0 * s, 0.6 * s, 5.0 * s,
               preset["hair_light"], preset["hair_dark"], s,
               ink=QPen(_qc(line, 120), max(0.6, 0.7 * s)), highlight=False)
    painter.restore()

    # ---- ribbons where the tails attach
    if style in ("twin_tails", "ponytail"):
        sides = (-1.0, 1.0) if style == "twin_tails" else (1.0,)
        for side in sides:
            _paint_ribbon(painter, cx + side * rx * 0.94, hy - ry * 0.44,
                          side, QColor(preset["eye"]).darker(135), s * 0.62)


def _paint_ribbon(painter, ax, ay, side, accent, s):
    """A small bow: two loops, a knot and two tails."""
    color = QColor(accent)
    for dy in (-1.0, 1.0):
        loop = QPainterPath()
        loop.moveTo(ax, ay + dy * 1.0 * s)
        loop.cubicTo(ax + side * 5.0 * s, ay + dy * 9.0 * s,
                     ax + side * 13.0 * s, ay + dy * 7.0 * s,
                     ax + side * 10.5 * s, ay + dy * 2.0 * s)
        loop.cubicTo(ax + side * 8.0 * s, ay - dy * 2.2 * s,
                     ax + side * 3.0 * s, ay - dy * 1.2 * s,
                     ax, ay + dy * 1.0 * s)
        loop.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.fillPath(loop, color.darker(112))
    tails = QPainterPath()
    tails.moveTo(ax, ay + 1.6 * s)
    tails.quadTo(ax + side * 3.0 * s, ay + 10.0 * s,
                 ax + side * 7.0 * s, ay + 15.0 * s)
    tails.quadTo(ax + side * 4.0 * s, ay + 7.0 * s,
                 ax + side * 1.0 * s, ay + 2.0 * s)
    tails.closeSubpath()
    painter.fillPath(tails, color.darker(135))
    knot = QPainterPath()
    knot.addEllipse(QPointF(ax, ay), 3.0 * s, 3.2 * s)
    painter.fillPath(knot, color.lighter(118))


# --------------------------------------------------------------- body

def _torso_path(cx, top, h, s):
    sh = 34.0 * s
    waist_y = top + 44.0 * s
    waist = 24.0 * s
    hem = 36.0 * s
    torso = QPainterPath()
    torso.moveTo(cx - sh * 0.94, top + 7.0 * s)
    torso.cubicTo(cx - sh * 0.86, top + 2.0 * s,
                  cx - 19.0 * s, top - 1.0 * s,
                  cx - 10.0 * s, top - 1.0 * s)
    torso.lineTo(cx + 10.0 * s, top - 1.0 * s)
    torso.cubicTo(cx + 19.0 * s, top - 1.0 * s,
                  cx + sh * 0.86, top + 2.0 * s,
                  cx + sh * 0.94, top + 7.0 * s)
    torso.cubicTo(cx + sh * 0.92, top + 24.0 * s,
                  cx + waist + 3.0 * s, waist_y - 10.0 * s,
                  cx + waist, waist_y)
    torso.cubicTo(cx + waist + 6.0 * s, waist_y + 14.0 * s,
                  cx + hem - 7.0 * s, h, cx + hem, h + 8.0 * s)
    torso.lineTo(cx - hem, h + 8.0 * s)
    torso.cubicTo(cx - hem + 7.0 * s, h,
                  cx - waist - 6.0 * s, waist_y + 14.0 * s,
                  cx - waist, waist_y)
    torso.cubicTo(cx - waist - 3.0 * s, waist_y - 10.0 * s,
                  cx - sh * 0.92, top + 24.0 * s,
                  cx - sh * 0.94, top + 7.0 * s)
    torso.closeSubpath()
    return torso


def _paint_arm(painter, a, preset, side, shoulder, hand, s, shirt_top,
               shirt_bot, accent):
    """Upper arm + forearm + hand, with a short puff sleeve and a cuff."""
    skin_pen = QPen(QColor(SKIN), max(4.2, 7.4 * s))
    skin_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    outline = QPen(_qc(SKIN_DEEP, 90), max(5.2, 9.4 * s))
    outline.setCapStyle(Qt.PenCapStyle.RoundCap)

    elbow = QPointF(shoulder.x() + side * (6.0 * s + abs(hand.x() - shoulder.x()) * 0.10),
                    (shoulder.y() + hand.y()) * 0.5)
    arm = QPainterPath(shoulder)
    arm.cubicTo(elbow.x(), elbow.y() - 6.0 * s,
                elbow.x() + side * 2.0 * s, elbow.y() + 4.0 * s,
                hand.x(), hand.y())

    painter.setPen(outline)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(arm)
    painter.setPen(skin_pen)
    painter.drawPath(arm)

    # sleeve cap: a rounded shoulder of fabric over the arm joint
    cap = QPainterPath()
    cap.addEllipse(QPointF(shoulder.x() + side * 1.0 * s, shoulder.y() + 0.5 * s),
                   8.4 * s, 9.0 * s)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(shirt_top.lighter(103))
    painter.drawPath(cap)

    # cuff + sleeve cap in the blouse fabric
    cuff_at = arm.pointAtPercent(0.30)
    sleeve_pen = QPen(shirt_top.lighter(106), max(4.6, 9.2 * s))
    sleeve_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(sleeve_pen)
    painter.drawLine(QPointF(shoulder.x() - side * 4.0 * s,
                             shoulder.y() - 1.0 * s), cuff_at)
    painter.setPen(QPen(_qc(shirt_bot.darker(215).name(), 130),
                        max(0.7, 0.8 * s)))
    painter.drawLine(QPointF(cuff_at.x() - 2.4 * s, cuff_at.y() - 1.0 * s),
                     QPointF(cuff_at.x() + 2.4 * s, cuff_at.y() + 1.0 * s))

    # hand: palm, thumb, three finger creases
    palm = QPainterPath()
    palm.addEllipse(hand, 5.4 * s, 6.2 * s)
    painter.setPen(QPen(_qc(SKIN_DEEP, 145), max(0.7, 0.8 * s)))
    painter.setBrush(QColor(SKIN).lighter(103))
    painter.drawPath(palm)
    painter.setPen(QPen(_qc(SKIN_DEEP, 135), max(0.6, 0.7 * s),
                        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    thumb = QPainterPath()
    thumb.moveTo(hand.x() + side * 2.0 * s, hand.y() - 3.4 * s)
    thumb.quadTo(hand.x() + side * 4.6 * s, hand.y() - 1.0 * s,
                 hand.x() + side * 3.2 * s, hand.y() + 1.6 * s)
    painter.drawPath(thumb)
    for i in (-1.4, 0.2, 1.6):
        painter.drawLine(
            QPointF(hand.x() + side * 3.6 * s, hand.y() + i * s),
            QPointF(hand.x() + side * 5.0 * s, hand.y() + (i + 0.6) * s))


def _paint_body(painter, a, preset, cx, hy, rx, ry, s, w, h,
                accent, hand_l, hand_r, top):
    """Shoulders, arms, blouse and skirt. Narrow shoulders against a large
    head is what makes the silhouette read as a girl, not a chess piece."""
    no_brush = Qt.BrushStyle.NoBrush
    shirt_top = QColor(preset["dress_top"])
    shirt_bot = QColor(preset["dress_bot"])
    sh = 34.0 * s

    # ---- arms behind the torso
    for side, hand in ((-1.0, hand_l), (1.0, hand_r)):
        shoulder = QPointF(cx + side * (sh - 6.0 * s), top + 6.0 * s)
        _paint_arm(painter, a, preset, side, shoulder, hand, s,
                   shirt_top, shirt_bot, accent)

    # ---- torso
    torso = _torso_path(cx, top, h, s)
    torso_grad = QLinearGradient(0.0, top, 0.0, h + 6.0 * s)
    torso_grad.setColorAt(0.0, shirt_top.lighter(116))
    torso_grad.setColorAt(0.5, shirt_top)
    torso_grad.setColorAt(1.0, shirt_bot)
    painter.fillPath(torso, QBrush(torso_grad))
    painter.save()
    painter.setClipPath(torso)
    edges = QLinearGradient(cx - sh, 0.0, cx + sh, 0.0)
    edges.setColorAt(0.0, _qc(shirt_bot.darker(185).name(), 130))
    edges.setColorAt(0.20, _qc(shirt_bot.darker(185).name(), 0))
    edges.setColorAt(0.80, _qc(shirt_bot.darker(185).name(), 0))
    edges.setColorAt(1.0, _qc(shirt_bot.darker(185).name(), 130))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(edges))
    painter.drawRect(QRectF(cx - sh, top - 8.0 * s, sh * 2.0, h - top + 16.0 * s))
    # soft chest light
    chest = QRadialGradient(QPointF(cx - 5.0 * s, top + 16.0 * s), 24.0 * s)
    chest.setColorAt(0.0, _qc("#ffffff", 40))
    chest.setColorAt(1.0, _qc("#ffffff", 0))
    painter.setBrush(QBrush(chest))
    painter.drawEllipse(QPointF(cx - 5.0 * s, top + 16.0 * s),
                        24.0 * s, 20.0 * s)
    painter.restore()
    painter.setPen(QPen(_qc(shirt_bot.darker(210).name(), 115),
                        max(0.8, 0.9 * s)))
    painter.setBrush(no_brush)
    painter.drawPath(torso)

    # ---- sailor collar: back band + two flaps with an accent stripe
    collar = QPainterPath()
    collar.moveTo(cx - 19.0 * s, top + 1.0 * s)
    collar.quadTo(cx, top + 9.0 * s, cx + 19.0 * s, top + 1.0 * s)
    collar.quadTo(cx + 15.0 * s, top - 5.0 * s, cx, top - 5.0 * s)
    collar.quadTo(cx - 15.0 * s, top - 5.0 * s, cx - 19.0 * s, top + 1.0 * s)
    collar.closeSubpath()
    painter.setPen(QPen(_qc(shirt_bot.darker(205).name(), 110),
                        max(0.7, 0.8 * s)))
    painter.setBrush(QColor("#f7f4fb"))
    painter.drawPath(collar)
    for side in (-1.0, 1.0):
        flap = QPainterPath()
        flap.moveTo(cx + side * 3.0 * s, top + 3.0 * s)
        flap.lineTo(cx + side * 15.0 * s, top + 2.0 * s)
        flap.lineTo(cx + side * 10.0 * s, top + 15.0 * s)
        flap.lineTo(cx + side * 3.5 * s, top + 7.0 * s)
        flap.closeSubpath()
        painter.setBrush(QColor("#f7f4fb"))
        painter.drawPath(flap)
        painter.setPen(QPen(QColor(accent), max(0.7, 1.0 * s)))
        painter.setBrush(no_brush)
        stripe = QPainterPath()
        stripe.moveTo(cx + side * 5.2 * s, top + 5.0 * s)
        stripe.lineTo(cx + side * 12.6 * s, top + 4.2 * s)
        painter.drawPath(stripe)

    # ---- ribbon at the throat
    _paint_ribbon(painter, cx, top + 11.0 * s, 1.0,
                  QColor(preset["eye"]).darker(125), s * 1.45)

    # ---- skirt with pleats
    painter.save()
    painter.setClipPath(torso)
    waist_y = top + 44.0 * s
    skirt = QPainterPath()
    skirt.moveTo(cx - 24.0 * s, waist_y)
    skirt.lineTo(cx + 24.0 * s, waist_y)
    skirt.lineTo(cx + 37.0 * s, h + 8.0 * s)
    skirt.lineTo(cx - 37.0 * s, h + 8.0 * s)
    skirt.closeSubpath()
    skirt_grad = QLinearGradient(0.0, waist_y, 0.0, h + 8.0 * s)
    skirt_grad.setColorAt(0.0, QColor(preset["dress_bot"]).lighter(118))
    skirt_grad.setColorAt(1.0, QColor(preset["dress_bot"]).darker(122))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(skirt_grad))
    painter.drawPath(skirt)
    for frac in (-0.72, -0.36, 0.0, 0.36, 0.72):
        pleat = QPainterPath()
        pleat.moveTo(cx + frac * 23.0 * s, waist_y + 2.0 * s)
        pleat.cubicTo(cx + frac * 27.0 * s, waist_y + 18.0 * s,
                      cx + frac * 34.0 * s, h - 12.0 * s,
                      cx + frac * 36.0 * s, h + 8.0 * s)
        painter.setPen(QPen(_qc(shirt_bot.darker(190).name(), 80),
                            max(0.8, 1.0 * s)))
        painter.drawPath(pleat)
    painter.restore()


def _paint_neck(painter, cx, hy, rx, ry, s):
    """Short tapered neck plus the shadow the chin casts on it."""
    top = hy + ry * 0.58
    bottom = hy + ry * 1.36
    neck = QPainterPath()
    neck.moveTo(cx - 5.6 * s, top)
    neck.cubicTo(cx - 5.4 * s, top + 8.0 * s,
                 cx - 6.8 * s, bottom - 5.0 * s,
                 cx - 7.4 * s, bottom)
    neck.lineTo(cx + 7.4 * s, bottom)
    neck.cubicTo(cx + 6.8 * s, bottom - 5.0 * s,
                 cx + 5.4 * s, top + 8.0 * s,
                 cx + 5.6 * s, top)
    neck.closeSubpath()
    painter.fillPath(neck, QColor(SKIN))
    painter.save()
    painter.setClipPath(neck)
    shadow = QLinearGradient(0.0, top, 0.0, top + ry * 0.52)
    shadow.setColorAt(0.0, _qc(SKIN_DEEP, 160))
    shadow.setColorAt(1.0, _qc(SKIN_DEEP, 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(shadow))
    painter.drawRect(QRectF(cx - 12.0 * s, top, 24.0 * s, ry * 0.56))
    painter.restore()


# --------------------------------------------------------------- composer

def paint_character(painter: QPainter, a: "CharacterAnimator",
                    preset: dict, w: int, h: int) -> None:
    """Paint one frame of the character described by ``preset``."""
    from ui.styles import STATE_COLORS

    style = preset.get("style", "twin_tails")
    s = w / CHAR_W
    sway = a.sway()
    cx = w / 2 + sway * 1.6 * s
    accent = QColor(STATE_COLORS.get(a.state, STATE_COLORS["IDLE"])[0])

    rx = 30.0 * s
    ry = 34.0 * s
    hy = 72.0 * s + a.breath() * 1.6 * s + a.head_bob() * s

    hand_l = QPointF(a.hands[0][0] * w, a.hands[0][1] * h)
    hand_r = QPointF(a.hands[1][0] * w, a.hands[1][1] * h)
    shoulder_y = hy + ry * 1.28

    _paint_hair_back(painter, preset, style, cx, hy, rx, ry, s, h)
    _paint_tails(painter, preset, style, cx, hy, rx, ry, s, sway, a.breath())
    _paint_body(painter, a, preset, cx, hy, rx, ry, s, w, h,
                accent, hand_l, hand_r, shoulder_y)
    _paint_neck(painter, cx, hy, rx, ry, s)

    # The head is one tilted group: that single transform is what makes
    # listening and thinking read as body language, not a static portrait.
    painter.save()
    pivot = QPointF(cx, hy + ry * 1.55)
    painter.translate(pivot)
    painter.rotate(a.head_tilt())
    painter.translate(-pivot.x(), -pivot.y())
    _paint_head(painter, a, preset, cx, hy, rx, ry, s, style, accent, h)
    painter.restore()

    # ---- state diamond floating above the head
    pulse = 0.5 + 0.5 * math.sin(a.t * 3.0)
    size = (4.6 + 1.4 * pulse) * s
    dy = hy - ry * 1.52 - pulse * 2.0 * s
    diamond = QPainterPath()
    diamond.moveTo(cx, dy - size)
    diamond.lineTo(cx + size, dy)
    diamond.lineTo(cx, dy + size)
    diamond.lineTo(cx - size, dy)
    diamond.closeSubpath()
    halo = QPainterPath()
    halo.addEllipse(QPointF(cx, dy), size * 2.0, size * 2.0)
    halo_grad = QRadialGradient(QPointF(cx, dy), size * 2.0)
    halo_grad.setColorAt(0.0, _qc(accent.name(), 110))
    halo_grad.setColorAt(1.0, _qc(accent.name(), 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(halo_grad))
    painter.drawPath(halo)
    painter.fillPath(diamond, accent)


def render_preview(preset_id: str, size: int = 120) -> "QImage":
    """Render one static frame of a preset (IDLE pose) into a transparent
    QImage — used by the Settings dialog for character thumbnails.

    Drawn at 2x and downsampled, so thin lash and hair lines stay smooth."""
    factor = 2
    big = QImage(size * factor, int(size * CHAR_H / CHAR_W) * factor,
                 QImage.Format.Format_ARGB32_Premultiplied)
    big.fill(Qt.GlobalColor.transparent)
    painter = QPainter(big)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        animator = CharacterAnimator()
        animator.tick(0.033)
        paint_character(painter, animator,
                        CHARACTER_PRESETS.get(preset_id,
                                              CHARACTER_PRESETS[DEFAULT_CHARACTER]),
                        big.width(), big.height())
    finally:
        painter.end()
    return big.scaled(size, int(size * CHAR_H / CHAR_W),
                      Qt.AspectRatioMode.IgnoreAspectRatio,
                      Qt.TransformationMode.SmoothTransformation)


class CharacterWidget(QWidget):
    """Frameless always-on-top character window that follows the island."""

    def __init__(self, settings=None, island=None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool
                         | Qt.WindowType.WindowTransparentForInput)
        self.settings = settings
        self.island = island
        self.animator = CharacterAnimator()
        self._apply_lip_sync_gain()
        self.preset_id = DEFAULT_CHARACTER
        if settings is not None:
            saved = str(settings.get("character.preset", DEFAULT_CHARACTER))
            if saved in CHARACTER_PRESETS:
                self.preset_id = saved

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Purely decorative: it must never steal hover/clicks — especially
        # from the island's gear/close buttons it may visually overlap.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.apply_scale()

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------- config

    def _apply_lip_sync_gain(self) -> None:
        if self.settings is None:
            return
        try:
            self.animator.lip_sync_gain = max(
                0.5, min(2.5, float(self.settings.get("character.lip_sync_gain", 1.0))))
        except Exception:
            self.animator.lip_sync_gain = 1.0

    def apply_scale(self) -> None:
        self._apply_lip_sync_gain()
        scale = self._scale()
        self.setFixedSize(int(CHAR_W * scale), int(CHAR_H * scale))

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

    @property
    def preset(self) -> dict:
        return CHARACTER_PRESETS.get(self.preset_id,
                                     CHARACTER_PRESETS[DEFAULT_CHARACTER])

    def set_preset(self, preset_id: str) -> bool:
        """Switch character (live). Returns True when the id was known."""
        if preset_id not in CHARACTER_PRESETS:
            return False
        self.preset_id = preset_id
        self.update()
        return True

    def set_state(self, state: str) -> None:
        self.animator.set_state(state)

    def set_mouth_level(self, level: float) -> None:
        self.animator.set_mouth_level(level)

    def set_emotion(self, emotion: str, seconds: float = 7.0) -> bool:
        """Show a facial emotion ("happy", "sad", "surprised", ...)."""
        return self.animator.set_emotion(emotion, seconds)

    def aim_gaze_at(self, global_point) -> None:
        """Turn the eyes toward an absolute screen position (the cursor).

        Normalized over roughly one head-height of travel, so the eyes
        track nearby movement without spinning wildly across the screen.
        """
        s = self._scale()
        head_x = self.x() + self.width() / 2
        head_y = self.y() + 58.0 * s
        reach = 240.0 * s
        self.animator.set_gaze((global_point.x() - head_x) / reach,
                               (global_point.y() - head_y) / reach)

    # ----------------------------------------------------------- animation

    def _tick(self) -> None:
        from PySide6.QtGui import QCursor

        self.aim_gaze_at(QCursor.pos())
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
            paint_character(painter, self.animator, self.preset,
                            self.width(), self.height())
        finally:
            painter.end()
