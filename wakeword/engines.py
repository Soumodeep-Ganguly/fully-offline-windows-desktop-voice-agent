"""Wake-word engines — both fully offline, both fed 32 ms frames.

``WhisperWakeEngine`` (default) needs no extra install: an adaptive energy
gate plus the existing speech-activity detector cut a short candidate clip
whenever somebody speaks, and that clip is transcribed with the local Whisper
model and matched against the phrase. Cost: one Whisper run per utterance.

``OpenWakeWordEngine`` is the low-power option: openwakeword's ONNX keyword
spotter scores every 80 ms of audio, so it costs ~1-2 % CPU and never runs
Whisper. Optional dependency (``pip install openwakeword``), imported lazily
like the other optional engines in this project.

Both engines return True from ``accept()`` on the single frame where the wake
word fires; the listener handles pausing and notification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from utils.logging import get_logger
from vad.base import EnergyVoiceGate, SpeechActivityDetector
from wakeword.detector import ScoreGate, WakeGate, matches_transcript, parse_phrases

log = get_logger("wakeword")


class WakeEngine:
    """Minimal interface: is it usable, load it, feed it frames."""

    name = "base"

    def is_available(self) -> bool:
        raise NotImplementedError

    def load(self) -> None:
        pass

    def accept(self, frame) -> bool:
        raise NotImplementedError

    def reset(self) -> None:
        pass


class WhisperWakeEngine(WakeEngine):
    """Phrase spotting by transcribing short speech candidates locally."""

    name = "whisper"

    def __init__(
        self,
        phrases,
        transcribe: Callable[[np.ndarray], str] | None = None,
        cooldown_s: float = 3.0,
        sensitivity: float = 0.5,
        silence_s: float = 0.35,
        max_clip_s: float = 3.0,
        pre_roll_s: float = 0.25,
        frame_duration_s: float = 0.032,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.phrases = parse_phrases(phrases)
        self.last_transcript = ""
        self._transcribe = transcribe
        self._on_error = on_error
        self._frame_duration_s = max(0.01, float(frame_duration_s))
        self._max_frames = max(1, int(max_clip_s / self._frame_duration_s))
        self._pre_frames = max(1, int(pre_roll_s / self._frame_duration_s))
        self._buffer: list[np.ndarray] = []
        self._pending = False
        self._errors = 0
        self._energy = EnergyVoiceGate()
        self._wake_gate = WakeGate(cooldown_s)
        self._detector = SpeechActivityDetector(
            frame_duration_s=self._frame_duration_s,
            silence_duration=silence_s,
            minimum_speech_duration=max(0.2, silence_s),
            maximum_duration=max_clip_s,
            sensitivity=sensitivity,
            on_speech_end=self._on_speech_end,
        )

    def is_available(self) -> bool:
        if self._transcribe is not None:
            return True
        try:
            import faster_whisper  # noqa: F401

            return True
        except Exception:
            return False

    def set_transcriber(self, transcribe: Callable[[np.ndarray], str]) -> None:
        """Attach the transcriber once the app's STT engine exists."""
        self._transcribe = transcribe

    # ---------------------------------------------------------------- audio

    def accept(self, frame) -> bool:
        self._buffer.append(np.asarray(frame, dtype=np.float32))
        self._pending = False
        try:
            probability = self._energy.probability(frame)
            self._detector.feed(probability)
        except Exception:  # noqa: BLE001 - never kill the listening thread
            return False
        self._trim()
        fired = self._pending
        self._pending = False
        return fired

    def _trim(self) -> None:
        limit = self._max_frames if self._detector.in_speech else self._pre_frames
        if len(self._buffer) > limit:
            self._buffer = self._buffer[-limit:]

    def _on_speech_end(self, _duration: float) -> None:
        audio = np.concatenate(self._buffer) if self._buffer else np.zeros(0, dtype=np.float32)
        self._buffer = []
        if audio.size == 0 or self._transcribe is None:
            return
        try:
            text = self._transcribe(audio)
        except Exception as exc:  # noqa: BLE001 - e.g. model not installed yet
            self._errors += 1
            if self._errors in (1, 10, 100) and self._on_error is not None:
                try:
                    self._on_error(str(exc))
                except Exception:
                    pass
            return
        self.last_transcript = text or ""
        if matches_transcript(self.last_transcript, self.phrases) \
                and self._wake_gate.try_fire():
            log.info("[WAKE] heard %r", self.last_transcript[:80])
            self._pending = True

    def reset(self) -> None:
        self._buffer = []
        self._pending = False
        self._detector.reset()
        self._energy = EnergyVoiceGate()


class OpenWakeWordEngine(WakeEngine):
    """openwakeword ONNX keyword spotter (optional dependency)."""

    name = "openwakeword"
    FRAME = 1280          # 80 ms at 16 kHz — what its models expect

    def __init__(self, phrases, model_path: str | Path | None = None,
                 threshold: float = 0.55, cooldown_s: float = 2.0) -> None:
        self.phrases = parse_phrases(phrases)
        self.model_path = Path(model_path) if model_path else None
        self._model = None
        self._labels: list[str] = []
        self._buffer: list[np.ndarray] = []
        self._gate = ScoreGate(threshold=threshold, cooldown_s=cooldown_s)

    def is_available(self) -> bool:
        try:
            import openwakeword  # noqa: F401

            return True
        except Exception:
            return False

    def load(self) -> None:
        if self._model is not None:
            return
        from openwakeword.model import Model  # type: ignore

        kwargs = {"inference_framework": "onnx"}
        if self.model_path is not None:
            kwargs["wakeword_models"] = [str(self.model_path)]
        self._model = Model(**kwargs)
        self._labels = list(getattr(self._model, "models", {}) or {})

    def accept(self, frame) -> bool:
        if self._model is None:
            try:
                self.load()
            except Exception as exc:  # noqa: BLE001 - missing model/package
                log.warning("openwakeword unavailable: %s", exc)
                return False
        self._buffer.append(np.asarray(frame, dtype=np.float32))
        pending = np.concatenate(self._buffer) if self._buffer else np.zeros(0, np.float32)
        fired = False
        while pending.size >= self.FRAME:
            chunk, pending = pending[: self.FRAME], pending[self.FRAME:]
            try:
                scores = self._model.predict((chunk * 32767).astype(np.int16))
                if self._labels:
                    score = max(float(scores.get(label, 0.0)) for label in self._labels)
                else:
                    score = max((float(v) for v in scores.values()), default=0.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("openwakeword predict failed: %s", exc)
                break
            if self._gate.feed(score):
                fired = True
        self._buffer = [pending] if pending.size else []
        return fired

    def reset(self) -> None:
        self._gate.reset()
        self._buffer = []


def build_engine(
    name: str,
    phrases,
    *,
    models_dir=None,
    transcribe: Callable[[np.ndarray], str] | None = None,
    threshold: float = 0.55,
    cooldown_s: float = 3.0,
    sensitivity: float = 0.5,
    on_error: Callable[[str], None] | None = None,
) -> WakeEngine:
    """Create the configured engine. Falls back to the Whisper engine."""
    engine = (name or "whisper").strip().lower()
    if engine in ("openwakeword", "open_wake_word", "oww"):
        model_path = None
        if models_dir is not None:
            first = parse_phrases(phrases)[0].replace(" ", "_")
            candidate = Path(models_dir) / "wakeword" / f"{first}.onnx"
            if candidate.exists():
                model_path = candidate
        return OpenWakeWordEngine(phrases, model_path=model_path,
                                  threshold=threshold, cooldown_s=cooldown_s)
    return WhisperWakeEngine(
        phrases,
        transcribe=transcribe,
        cooldown_s=cooldown_s,
        sensitivity=sensitivity,
        on_error=on_error,
    )
