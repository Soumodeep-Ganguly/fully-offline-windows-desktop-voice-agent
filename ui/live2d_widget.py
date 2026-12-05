"""Live2D character window — real Cubism models rendered via live2d-py.

Mirrors the interface of ``ui.character_widget.CharacterWidget`` exactly
(``set_state`` / ``set_mouth_level`` / ``follow_island`` / ``apply_scale`` /
``set_preset``) so the application can swap between the procedural painter
and a real Live2D model without touching any pipeline code.

Rendering: ``live2d.v3`` (Cubism 3+) on a QOpenGLWidget inside a frameless,
translucent, always-on-top Qt.Tool window. Transparency uses the known
recipe: alpha-buffered surface format + ``live2d.clearBuffer()`` in
paintGL + WA_TranslucentBackground on the container.

The heavy import happens lazily in ``initializeGL`` so merely importing this
module never fails when live2d-py is not installed — use
:func:`live2d_available` to check.
"""

from __future__ import annotations

import random

from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ui.character_widget import CHAR_H, CHAR_W, CharacterAnimator
from utils.logging import get_logger

log = get_logger("live2d")

_MOUTH_PARAM = "ParamMouthOpenY"

# Agent state -> (motion group hint, expression index hint). Motion groups
# and expressions differ per model; every access is guarded, so missing
# groups simply mean "keep whatever is playing".
_STATE_EXPRESSION = {
    "THINKING": 1,
    "LISTENING": 0,
    "ERROR": -1,      # last expression (often a troubled face)
}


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


class _Live2DGL(QOpenGLWidget):
    """The actual GL surface that owns the Cubism model."""

    def __init__(self, model_path: str, parent=None) -> None:
        super().__init__(parent)
        self.model_path = str(model_path)
        self.model = None
        self._mouth_target = 0.0
        self._pending_state = "IDLE"
        self.load_failed = False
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
        self._load_model_layout()
        self._apply_state_motion(self._pending_state)

    def _load_model_layout(self) -> None:
        """Read the model3.json directly to learn its motion groups and
        expression names — per-model ids differ, so nothing here may raise."""
        self._idle_group = None
        self._expressions: list[str] = []
        try:
            import json

            from pathlib import Path

            data = json.loads(
                Path(self.model_path).read_text(encoding="utf-8"))
            refs = data.get("FileReferences", {})
            groups = list((refs.get("Motions") or {}).keys())
            lower = [g for g in groups if "idle" in g.lower()]
            self._idle_group = lower[0] if lower else (
                groups[0] if len(groups) == 1 else None)
            for exp in refs.get("Expressions") or []:
                if isinstance(exp, dict) and exp.get("Name"):
                    self._expressions.append(str(exp["Name"]))
                elif isinstance(exp, str):
                    self._expressions.append(Path(exp).stem)
        except Exception:
            pass

    def paintGL(self) -> None:
        if self.model is None:
            return
        self._live2d.clearBuffer()
        m = self.model
        # Lip sync: smoothed RMS from the TTS pipeline drives the mouth.
        try:
            m.SetParameterValue(_MOUTH_PARAM, self._mouth_target, 0.6)
        except Exception:
            pass
        m.Update()
        m.Draw()

    def resizeGL(self, w: int, h: int) -> None:
        if self.model is not None:
            self.model.Resize(max(1, w), max(1, h))

    # ------------------------------------------------------------- control

    def set_mouth(self, level: float) -> None:
        self._mouth_target = max(0.0, min(1.0, float(level)))

    def set_agent_state(self, state: str) -> None:
        self._pending_state = state
        if self.model is not None:
            self._apply_state_motion(state)

    def _apply_state_motion(self, state: str) -> None:
        """Best-effort motion/expression for an agent state; never raises."""
        if self.model is None:
            return
        m = self.model
        # Ambient idle motion when nothing else fits.
        if state == "IDLE":
            group = getattr(self, "_idle_group", None)
            if group:
                try:
                    m.StartMotionGroup(group, 2)
                except Exception:
                    pass
            return
        # Expressions where available (index hints per state).
        idx = _STATE_EXPRESSION.get(state)
        expressions = getattr(self, "_expressions", [])
        if idx is not None and expressions:
            try:
                name = expressions[max(0, min(idx, len(expressions) - 1))] \
                    if idx >= 0 else expressions[-1]
                m.SetExpression(name)
            except Exception:
                pass

    def shutdown(self) -> None:
        self.timer.stop()
        self.model = None


class Live2DCharacterWidget(QWidget):
    """Top-level tool window hosting the GL surface. Interface-compatible
    with ui.character_widget.CharacterWidget."""

    def __init__(self, settings=None, island=None, model_path: str = "",
                 preset_id: str = "", on_load_failed=None) -> None:
        super().__init__(None, Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.settings = settings
        self.island = island
        self.preset_id = preset_id          # the model folder name
        self.animator = CharacterAnimator()  # mouth smoothing + state book
        self.on_load_failed = on_load_failed
        self._load_failure_handled = False

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Purely decorative: it must never steal hover/clicks from the
        # island's gear/close buttons.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self.gl = _Live2DGL(model_path, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.gl)

        self.apply_scale()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    # ------------------------------------------------------------- config

    def apply_scale(self) -> None:
        scale = self._scale()
        self.setFixedSize(int(CHAR_W * scale * 1.6),
                          int(CHAR_H * scale * 1.4))
        if self.island is not None:
            self.follow_island(self.island.pos())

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
        # Interface parity with the procedural widget; palette-less here.
        return {"label": self.preset_id or "Live2D", "style": "live2d"}

    def set_preset(self, preset_id: str) -> bool:
        """Model switching requires recreating the GL surface — report
        support so the application can rebuild this widget instead."""
        return False

    def set_state(self, state: str) -> None:
        self.animator.set_state(state)
        self.gl.set_agent_state(state)

    def set_mouth_level(self, level: float) -> None:
        self.animator.set_mouth_level(level)
        self.gl.set_mouth(level)

    def set_emotion(self, emotion: str, seconds: float = 7.0) -> bool:
        # Interface parity with the procedural widget: the animator tracks
        # it so a future expression mapping can use it; the Cubism model
        # itself has no generic emotion parameter to drive here.
        return self.animator.set_emotion(emotion, seconds)

    # ----------------------------------------------------------- animation

    def _tick(self) -> None:
        # Animator only smooths the mouth target; rendering runs on the GL
        # widget's own timer.
        self.animator.tick(0.033)
        if (self.gl.load_failed and not self._load_failure_handled):
            self._load_failure_handled = True
            if callable(self.on_load_failed):
                try:
                    self.on_load_failed()
                except Exception:
                    pass

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.island is not None:
            self.follow_island(self.island.pos())

    def shutdown(self) -> None:
        self._timer.stop()
        self.gl.shutdown()
