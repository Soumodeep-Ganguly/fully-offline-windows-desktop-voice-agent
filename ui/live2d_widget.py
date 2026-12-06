"""Live2D character window — real Cubism models rendered via live2d-py.

Mirrors the interface of ``ui.character_widget.CharacterWidget`` exactly
(``set_state`` / ``set_mouth_level`` / ``follow_island`` / ``apply_scale`` /
``set_preset`` / ``set_emotion``) so the application can swap between the
procedural painter and a real Live2D model without touching any pipeline code.

Why the model's own motions are not used
---------------------------------------
The bundled motion files animate *every* channel, ``ParamMouthOpenY``
included. Every frame inside ``LAppModel.Update()`` runs
``LoadParameters -> motion -> SaveParameters -> blink/breath -> mesh``, so a
value written before ``Update()`` is blended away by the running motion — the
mouth never opens and the head ignores the mouse. Writing after ``Update()``
is a no-op for the frame, because the mesh is already built.

So this widget drives the rig itself, from the pure-python
:class:`Live2DAnimator` (no Qt, no live2d, fully testable):

* lip sync + mouth shape (``ParamMouthOpenY`` / ``ParamMouthForm``),
* cursor gaze (``ParamEyeBallX/Y`` plus head turn ``ParamAngleX/Y/Z``),
* gestures per agent state (``ParamArmLA/RA``, body lean, head tilt) —
  listening raises a hand, thinking brings one to the chin, speaking gestures,
* expressions (brow form, eye smile, cheek),
* blinking, breathing and hair sway,
* a little dance whenever other applications are playing music,
* a bored slump (and a slow sink onto the island) after a long idle.

Rendering stays on one 25 ms QTimer (~40 fps) in a frameless, translucent,
always-on-top ``Qt.Tool`` window that ignores the mouse entirely
(``WindowTransparentForInput``), so it can never swallow clicks meant for the
island underneath it.

The heavy import happens lazily in ``initializeGL`` so merely importing this
module never fails when live2d-py is not installed — use
:func:`live2d_available` to check.
"""

from __future__ import annotations

import math
import random

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QVBoxLayout, QWidget

from utils.logging import get_logger

log = get_logger("live2d")

# Her standing height in pixels at scale 1.0. She is deliberately shorter
# than the old 250 px window — she stood taller than the island.
BASE_H = 200

# How far she sinks into the island when bored, as a fraction of her height.
SIT_DROP = 0.20

# Master lip-sync gain; the settings slider scales it (0.5 .. 2.5).
_MOUTH_GAIN = 6.0

# Every parameter this widget writes. Models missing an id simply skip it.
CONTROLLED_PARAMS = (
    "ParamMouthOpenY", "ParamMouthForm",
    "ParamAngleX", "ParamAngleY", "ParamAngleZ",
    "ParamBodyAngleX", "ParamBodyAngleZ",
    "ParamEyeBallX", "ParamEyeBallY",
    "ParamEyeLOpen", "ParamEyeROpen",
    "ParamEyeLSmile", "ParamEyeRSmile",
    "ParamBrowLForm", "ParamBrowRForm",
    "ParamArmLA", "ParamArmRA",
    "ParamCheek", "ParamHairAhoge", "ParamBreath",
)

# Resting arm values per state (left, right). -10 is the rig's arm-down pose,
# 0 raises the arm; the shipped motions move in the same range.
_STATE_ARMS = {
    "IDLE": (-9.0, -9.0),
    "LISTENING": (-9.0, 1.5),
    "TRANSCRIBING": (-6.0, 0.5),
    "THINKING": (2.0, -9.0),
    "EXECUTING_TOOL": (-2.0, -2.0),
    "SPEAKING": (-4.5, -4.5),
    "ERROR": (3.5, 3.5),
}

# Base head pose per state: (turn, nod, tilt) in degrees.
_STATE_HEAD = {
    "LISTENING": (0.0, 2.0, -5.0),
    "TRANSCRIBING": (2.0, -3.0, 2.0),
    "THINKING": (4.0, 5.0, 6.0),
    "EXECUTING_TOOL": (0.0, -2.0, -2.0),
    "ERROR": (0.0, 1.0, 2.0),
}

# Face targets per emotion (Cubism standard ids).
_EMOTION_FACE = {
    "happy": {"eye_smile": 0.85, "mouth_form": 0.85, "brow": 0.25,
              "cheek": 0.55},
    "sad": {"eye_smile": 0.0, "mouth_form": -0.75, "brow": -0.65,
            "cheek": -0.1},
    "surprised": {"eye_smile": 0.0, "mouth_form": 0.20, "brow": 0.85,
                  "cheek": 0.15},
    "curious": {"eye_smile": 0.15, "mouth_form": 0.25, "brow": 0.55,
                "cheek": 0.15},
    "neutral": {"eye_smile": 0.0, "mouth_form": 0.0, "brow": 0.0,
                "cheek": 0.0},
}

_EMOTIONS = tuple(_EMOTION_FACE)

_MUSIC_STATES = ("IDLE", "SPEAKING")


def _approach(current: float, target: float, rate: float, dt: float) -> float:
    """Frame-rate independent exponential easing."""
    return current + (target - current) * (1.0 - math.exp(-rate * dt))


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def live2d_available() -> bool:
    try:
        import live2d.v3  # noqa: F401

        return True
    except Exception:
        return False


_initialized = False


def preinit() -> bool:
    """Initialize the Cubism framework.

    MUST run before the QApplication is constructed — the native Cubism
    framework misbehaves (access violations on first model load) when
    initialized after a Qt application/context already exists. Idempotent
    and exception-safe: returns False when live2d-py is not installed."""
    global _initialized
    if _initialized:
        return True
    try:
        import live2d.v3 as live2d

        live2d.init()
        _initialized = True
        return True
    except Exception:
        return False


def _surface_format() -> QSurfaceFormat:
    fmt = QSurfaceFormat()
    fmt.setAlphaBufferSize(8)
    fmt.setSamples(4)
    return fmt


class Live2DAnimator:
    """Agent state + audio + cursor + music -> Cubism parameter values.

    Pure python on purpose: every behaviour (lip sync, gaze, gestures, dance,
    boredom, blinking) is unit-testable without a GL context, a model file or
    an audio device.
    """

    BORED_AFTER = 45.0
    BLINK_DURATION = 0.13

    def __init__(self, settings=None) -> None:
        self.settings = settings
        self.state = "IDLE"
        self.t = 0.0
        self.mouth = 0.0                  # smoothed 0..1
        self.emotion = "neutral"
        self.gaze = (0.0, 0.0)            # eased cursor gaze, -1..1
        self.blink = 1.0                  # 0..1 lid opening from blinking
        self.dance = 0.0                  # eased 0..1
        self.bored = 0.0                  # eased 0..1

        self._mouth_target = 0.0
        self._gaze_target = (0.0, 0.0)
        self._emotion_left = 0.0
        self._emotion_w = 0.0
        self._blink_in = random.uniform(2.0, 5.5)
        self._blink_left = 0.0
        self._double_blink = False
        self._arms = _STATE_ARMS["IDLE"]
        self._idle_for = 0.0
        self._music = False
        self._dance_left = 0.0
        self._dance_in = random.uniform(5.0, 12.0)
        self._values = {pid: 0.0 for pid in CONTROLLED_PARAMS}

    # -------------------------------------------------------------- inputs

    def set_state(self, state: str) -> None:
        if state == self.state:
            return
        self.state = state
        self._idle_for = 0.0               # any activity means "not bored"
        if state != "SPEAKING":
            self._mouth_target = 0.0

    def set_mouth_level(self, level: float) -> None:
        """Raw RMS from the TTS speaker (roughly 0..1)."""
        if self.state != "SPEAKING":
            return
        gain = _MOUTH_GAIN * self._sensitivity()
        self._mouth_target = _clamp(float(level) * gain, 0.0, 1.0)
        if self._mouth_target > 0.05:
            self._idle_for = 0.0

    def set_emotion(self, emotion: str, seconds: float = 6.0) -> bool:
        if emotion not in _EMOTION_FACE:
            return False
        self.emotion = emotion
        self._emotion_left = 0.0 if emotion == "neutral" else max(0.5, float(seconds))
        if emotion == "neutral":
            self._emotion_w = 0.0
        return True

    def set_gaze(self, x: float, y: float) -> None:
        """Aim the eyes/head at a point, normalized -1..1 (right / down)."""
        self._gaze_target = (_clamp(float(x), -1.0, 1.0),
                             _clamp(float(y), -1.0, 1.0))

    def set_music(self, playing: bool) -> None:
        self._music = bool(playing)

    @property
    def is_dancing(self) -> bool:
        return self.dance > 0.2

    @property
    def is_bored(self) -> bool:
        return self.bored > 0.5

    def sit_offset(self) -> float:
        """0..1 how far she has sunk onto the island (boredom pose)."""
        return self.bored

    def _sensitivity(self) -> float:
        if self.settings is None:
            return 1.0
        try:
            return _clamp(float(self.settings.get("character.lip_sync_gain", 1.0)),
                          0.5, 2.5)
        except Exception:
            return 1.0

    # ---------------------------------------------------------------- tick

    def tick(self, dt: float) -> None:
        if dt <= 0.0:
            return
        dt = min(dt, 0.1)
        self.t += dt
        self._tick_mouth(dt)
        self._tick_blink(dt)
        self._tick_emotion(dt)
        self._tick_mood(dt)
        self._tick_arms(dt)
        self._compose()

    def _tick_mouth(self, dt: float) -> None:
        # Between speaker callbacks the last level has to fade out.
        self._mouth_target *= math.exp(-dt / 0.09)
        rate = 30.0 if self._mouth_target > self.mouth else 13.0
        self.mouth = _clamp(_approach(self.mouth, self._mouth_target, rate, dt),
                            0.0, 1.0)

    def _tick_blink(self, dt: float) -> None:
        if self._blink_left > 0.0:
            self._blink_left -= dt
            if (self._blink_left <= 0.0 and not self._double_blink
                    and random.random() < 0.22):
                self._blink_left = 0.08
                self._double_blink = True
        else:
            self._blink_in -= dt
            if self._blink_in <= 0.0:
                self._blink_left = self.BLINK_DURATION
                self._blink_in = random.uniform(2.2, 6.0)
                self._double_blink = False
        if self._blink_left <= 0.0:
            self.blink = 1.0
            return
        span = max(0.001, self.BLINK_DURATION)
        phase = min(1.0, max(0.0, self._blink_left / span))
        self.blink = max(0.05, 1.0 - 0.95 * math.sin(math.pi * phase))

    def _tick_emotion(self, dt: float) -> None:
        if self.emotion != "neutral":
            self._emotion_left = max(0.0, self._emotion_left - dt)
        target = 1.0 if self._emotion_left > 0.0 else 0.0
        self._emotion_w = _clamp(_approach(self._emotion_w, target, 3.0, dt),
                                 0.0, 1.0)
        if target == 0.0 and self._emotion_w < 0.01:
            self._emotion_w = 0.0
            self.emotion = "neutral"

    def _tick_mood(self, dt: float) -> None:
        if self.state == "IDLE" and self.mouth < 0.05 and not self._music:
            self._idle_for += dt
        else:
            self._idle_for = 0.0
        bored_target = 1.0 if self._idle_for >= self.BORED_AFTER else 0.0
        self.bored = _clamp(
            _approach(self.bored, bored_target, 1.4 if bored_target else 3.0, dt),
            0.0, 1.0)

        # Occasionally, not constantly: dance for a few seconds, then rest.
        if (self._music and self.state in _MUSIC_STATES
                and self.bored < 0.35):
            if self._dance_left > 0.0:
                self._dance_left -= dt
            else:
                self._dance_in -= dt
                if self._dance_in <= 0.0:
                    self._dance_left = random.uniform(4.0, 8.0)
                    self._dance_in = random.uniform(16.0, 32.0)
        else:
            self._dance_left = 0.0
        self.dance = _clamp(
            _approach(self.dance, 1.0 if self._dance_left > 0.0 else 0.0,
                      1.6, dt), 0.0, 1.0)

        gx, gy = self._gaze_target
        self.gaze = (self.gaze[0] + (gx - self.gaze[0]) * (1.0 - math.exp(-8.0 * dt)),
                     self.gaze[1] + (gy - self.gaze[1]) * (1.0 - math.exp(-8.0 * dt)))

    def _tick_arms(self, dt: float) -> None:
        left, right = _STATE_ARMS.get(self.state, _STATE_ARMS["IDLE"])
        # Idle motion keeps the arms a little alive instead of frozen.
        life = math.sin(self.t * 1.3) * 0.6
        left += life
        right -= life
        if self.state == "SPEAKING":
            left += self.mouth * 2.0
            right -= self.mouth * 1.5
        if self.state == "LISTENING":
            right += math.sin(self.t * 2.4) * 1.2
        if self.dance > 0.01:
            beat = math.sin(self.t * math.tau * 1.7)
            left = left * (1.0 - self.dance) + (-1.0 - 5.0 * beat) * self.dance
            right = right * (1.0 - self.dance) + (-1.0 + 5.0 * beat) * self.dance
        rate = 5.0
        self._arms = (_approach(self._arms[0], left, rate, dt),
                      _approach(self._arms[1], right, rate, dt))

    def _eye_open(self) -> float:
        base = 1.0 - 0.45 * self.bored
        if self.emotion == "sad":
            base *= 0.75
        elif self.emotion == "surprised":
            base = min(1.0, base + 0.1)
        return _clamp(base * self.blink, 0.0, 1.0)

    def _compose(self) -> None:
        """Write the current frame into ``self._values``."""
        gx, gy = self.gaze
        beat = math.sin(self.t * math.tau * 1.7) * self.dance
        sway = math.sin(self.t * 1.05)
        breath = math.sin(self.t * 1.6)
        hx, hy, hz = _STATE_HEAD.get(self.state, (0.0, 0.0, 0.0))
        face = _EMOTION_FACE[self.emotion]
        w = self._emotion_w

        openness = self._eye_open()
        mouth_curve = 0.15 + (face["mouth_form"] - 0.15) * w
        if self.state == "SPEAKING":
            mouth_curve += math.sin(self.t * 3.0) * 0.12
        if self.bored > 0.3:
            mouth_curve -= 0.25 * self.bored

        brow = face["brow"] * w
        brow += {"THINKING": 0.45, "EXECUTING_TOOL": 0.3,
                 "ERROR": -0.6}.get(self.state, 0.0)

        values = self._values
        values["ParamMouthOpenY"] = _clamp(self.mouth, 0.0, 1.0)
        values["ParamMouthForm"] = _clamp(mouth_curve, -1.0, 1.0)
        values["ParamAngleX"] = _clamp(hx + gx * 16.0 + beat * 2.5, -30.0, 30.0)
        values["ParamAngleY"] = _clamp(hy - gy * 11.0 - 7.0 * self.bored,
                                       -30.0, 30.0)
        values["ParamAngleZ"] = _clamp(
            hz + gx * 2.5 + sway * 1.2 + beat * 3.5 + 4.0 * self.bored,
            -30.0, 30.0)
        values["ParamBodyAngleX"] = _clamp(sway * 2.0 + beat * 2.5, -10.0, 10.0)
        values["ParamBodyAngleZ"] = _clamp(
            sway * 1.0 + beat * 5.0 + 5.0 * self.bored, -10.0, 10.0)
        values["ParamEyeBallX"] = _clamp(gx * 0.9, -1.0, 1.0)
        values["ParamEyeBallY"] = _clamp(-gy * 0.8, -1.0, 1.0)
        values["ParamEyeLOpen"] = openness
        values["ParamEyeROpen"] = openness
        values["ParamEyeLSmile"] = _clamp(face["eye_smile"] * w, 0.0, 1.0)
        values["ParamEyeRSmile"] = values["ParamEyeLSmile"]
        # Asymmetric brows read as interested rather than robotic.
        values["ParamBrowLForm"] = _clamp(brow + 0.05, -1.0, 1.0)
        values["ParamBrowRForm"] = _clamp(brow - 0.05, -1.0, 1.0)
        values["ParamArmLA"] = _clamp(self._arms[0], -10.0, 10.0)
        values["ParamArmRA"] = _clamp(self._arms[1], -10.0, 10.0)
        values["ParamCheek"] = _clamp(face["cheek"] * w, 0.0, 1.0)
        values["ParamHairAhoge"] = _clamp(sway * 3.0 + beat * 2.5, -10.0, 10.0)
        values["ParamBreath"] = _clamp(0.5 + 0.5 * breath, 0.0, 1.0)

    def params(self) -> dict[str, float]:
        """Current frame's parameter values (call after :meth:`tick`)."""
        return dict(self._values)


class _Live2DGL(QOpenGLWidget):
    """The actual GL surface that owns the Cubism model."""

    def __init__(self, model_path: str, settings=None, parent=None) -> None:
        super().__init__(parent)
        self.model_path = str(model_path)
        self.model = None
        self.load_failed = False
        self.on_ready = None                 # callback(canvas_aspect)
        self.animator = Live2DAnimator(settings)
        self._model_ids: set[str] = set()
        self.setFormat(_surface_format())
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAutoFillBackground(False)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update)   # -> repaint via update()
        self.timer.start(25)                      # ~40 fps, low CPU

    # ------------------------------------------------------------- GL hooks

    def initializeGL(self) -> None:
        import live2d.v3 as live2d

        # preinit() ran before the QApplication (see main.py); glInit
        # belongs here, where the GL context is current.
        live2d.glInit()
        self._live2d = live2d
        self.model = live2d.LAppModel()
        try:
            self.model.LoadModelJson(self.model_path)
        except Exception as exc:
            # Do NOT raise out of a Qt virtual: report via load_failed so
            # the container can fall back to the procedural character.
            log.error("Failed to load Live2D model %s: %s",
                      self.model_path, exc)
            self.model = None
            self.load_failed = True
            return
        self.model.Resize(max(1, self.width()), max(1, self.height()))
        # We animate blink/breath/pose ourselves; Cubism's own components
        # would fight the values we write each frame.
        for setter in ("SetAutoBlinkEnable", "SetAutoBreathEnable"):
            try:
                getattr(self.model, setter)(False)
            except Exception:
                pass
        # Motion files animate the mouth and head, which is exactly what the
        # lip sync and mouse-follow need to own. Stop them for good.
        try:
            self.model.StopAllMotions()
        except Exception:
            pass
        try:
            self._model_ids = set(self.model.GetParamIds())
        except Exception:
            self._model_ids = set()
        log.info("Live2D model ready: %s (params %d)",
                 self.model_path.rsplit("\\", 1)[-1], len(self._model_ids))
        self._report_canvas()

    def _report_canvas(self) -> None:
        """Tell the container how wide the model is so it can size itself."""
        if self.model is None or not callable(self.on_ready):
            return
        try:
            size = self.model.GetCanvasSize()
            try:
                w, h = float(size.width()), float(size.height())
            except Exception:
                w, h = float(size[0]), float(size[1])
            if w > 0 and h > 0:
                log.info("Live2D canvas %.0fx%.0f (aspect %.2f)",
                         w, h, w / h)
                self.on_ready(w / h)
        except Exception as exc:
            log.warning("Live2D canvas size unavailable: %r", exc)

    # ------------------------------------------------------------- control

    def set_mouth(self, level: float) -> None:
        self.animator.set_mouth_level(level)

    def set_emotion(self, emotion: str, seconds: float = 6.0) -> None:
        self.animator.set_emotion(emotion, seconds)

    def set_agent_state(self, state: str) -> None:
        self.animator.set_state(state)

    def set_gaze(self, x: float, y: float) -> None:
        self.animator.set_gaze(x, y)

    def set_music(self, playing: bool) -> None:
        self.animator.set_music(playing)

    def sit_offset(self) -> float:
        return self.animator.sit_offset()

    # --------------------------------------------------------------- paint

    def paintGL(self) -> None:
        if self.model is None:
            return
        now = self._elapsed()
        self.animator.tick(now)
        for param, value in self.animator.params().items():
            if param not in self._model_ids:
                continue
            try:
                # SetAndSave writes the value *and* the "saved" slot that
                # Update() loads back at the start of the next frame.
                self.model.SetParameterValue(param, value, 1.0)
            except Exception:
                continue
        self._live2d.clearBuffer()
        self.model.Update()
        self.model.Draw()

    def _elapsed(self) -> float:
        """Wall-clock delta since the previous frame (fallback 25 ms)."""
        import time

        last = getattr(self, "_last_frame", 0.0)
        now = time.perf_counter()
        self._last_frame = now
        if last <= 0.0:
            return 0.025
        return min(0.08, max(0.005, now - last))

    def resizeGL(self, w: int, h: int) -> None:
        if self.model is not None:
            self.model.Resize(max(1, w), max(1, h))

    def shutdown(self) -> None:
        self.timer.stop()
        self.model = None


class Live2DCharacterWidget(QWidget):
    """Top-level tool window hosting the GL surface. Interface-compatible
    with ``ui.character_widget.CharacterWidget``."""

    # The model's feet are the bottom of its canvas, so the window's bottom
    # edge is what has to meet the top of the island.
    FEET_OVERLAP = 5

    def __init__(self, settings=None, island=None, model_path: str = "",
                 preset_id: str = "", on_load_failed=None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool
                         | Qt.WindowType.WindowTransparentForInput)
        self.settings = settings
        self.island = island
        self.preset_id = preset_id          # the model folder name
        self.on_load_failed = on_load_failed
        self._load_failure_handled = False
        self._aspect = 0.62                  # until the canvas reports itself
        self._sit_px = 0
        self._music = False
        self._music_poll = 0.0
        self._monitor = None

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Purely decorative: it must never steal hover/clicks from the
        # island's gear/close buttons.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self.gl = _Live2DGL(model_path, settings, self)
        self.gl.on_ready = self._on_model_ready
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.gl)

        self.apply_scale()
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------- config

    @property
    def animator(self) -> Live2DAnimator:
        return self.gl.animator

    def _on_model_ready(self, aspect: float) -> None:
        """The GL surface now knows the model's canvas shape."""
        if 0.2 < aspect < 2.5:
            self._aspect = aspect
        self.apply_scale()

    def apply_scale(self) -> None:
        scale = self._scale()
        height = max(120, int(BASE_H * scale))
        width = max(80, int(height * self._aspect))
        self.setFixedSize(width, height)
        if self.island is not None:
            self.follow_island(self.island.pos())

    def _scale(self) -> float:
        try:
            value = self.settings.get("character.scale", 1.0)
            return max(0.5, min(2.0, float(value)))
        except Exception:
            return 1.0

    def follow_island(self, island_pos) -> None:
        """Stand the model on the island: horizontally centred on the pill,
        feet on its top edge (plus the bored sink offset)."""
        from ui.floating_widget import WIDGET_W

        x = island_pos.x() + (WIDGET_W - self.width()) // 2
        y = island_pos.y() - self.height() + self.FEET_OVERLAP + self._sit_px
        self.move(x, y)

    # --------------------------------------------------------------- state

    @property
    def preset(self) -> dict:
        # Interface parity with the procedural widget; palette-less here.
        return {"label": self.preset_id or "Live2D", "style": "live2d"}

    def set_preset(self, preset_id: str) -> bool:
        """Model switching requires recreating the GL surface — report
        support so the application can rebuild this widget instead."""
        return False

    def set_state(self, state: str) -> None:
        self.gl.set_agent_state(state)

    def set_mouth_level(self, level: float) -> None:
        self.gl.set_mouth(level)

    def set_emotion(self, emotion: str, seconds: float = 6.0) -> bool:
        return self.animator.set_emotion(emotion, seconds)

    # ----------------------------------------------------------- animation

    def _tick(self) -> None:
        from PySide6.QtGui import QCursor

        self.animator.set_gaze(*self._gaze_for(QCursor.pos()))
        self._poll_music(0.05)
        self._sync_pose()
        if self.gl.load_failed and not self._load_failure_handled:
            self._load_failure_handled = True
            if callable(self.on_load_failed):
                try:
                    self.on_load_failed()
                except Exception:
                    pass

    def _gaze_for(self, global_point) -> tuple[float, float]:
        """Cursor position -> normalized gaze (right / down, -1..1)."""
        head_x = self.x() + self.width() / 2.0
        head_y = self.y() + self.height() * 0.18
        reach = max(120.0, self.width() * 3.0)
        return ((global_point.x() - head_x) / reach,
                (global_point.y() - head_y) / reach)

    def _sync_pose(self) -> None:
        """Sink onto the island while bored, and stand back up on activity."""
        target = int(self.animator.sit_offset() * self.height() * SIT_DROP)
        if target == self._sit_px:
            return
        self._sit_px = target
        if self.island is not None:
            self.follow_island(self.island.pos())

    def _poll_music(self, interval: float) -> None:
        """Ask the loopback monitor (twice a second) whether music is on."""
        self._music_poll += interval
        if self._music_poll < 0.5:
            return
        self._music_poll = 0.0
        if self._monitor is None:
            return
        try:
            playing = self._monitor.is_active()
        except Exception:
            playing = False
        # Our own voice is not a dance cue.
        if self.animator.state == "SPEAKING":
            playing = False
        if playing != self._music:
            self._music = playing
            self.gl.set_music(playing)

    def _start_monitor(self) -> None:
        if self._monitor is not None:
            return
        try:
            from audio.output_monitor import OutputActivityMonitor

            monitor = OutputActivityMonitor()
            monitor.start()
            self._monitor = monitor
        except Exception:
            self._monitor = None

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._start_monitor()
        if self.island is not None:
            self.follow_island(self.island.pos())

    def shutdown(self) -> None:
        self._timer.stop()
        if self._monitor is not None:
            try:
                self._monitor.stop()
            except Exception:
                pass
            self._monitor = None
        self.gl.shutdown()
