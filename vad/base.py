"""VAD interfaces.

``VADEngine`` is the model wrapper (Silero ONNX). ``SpeechActivityDetector``
is the pure state machine that turns per-frame speech probabilities into
speech-start / speech-end events — it is fully unit-testable without a model.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Callable


class VADEngine(ABC):
    """Wraps a VAD model. Implementations must be CPU-friendly."""

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def probability(self, frame: object) -> float:
        """Speech probability (0..1) for one audio frame."""
        ...


class SpeechActivityDetector:
    """Turns VAD probabilities into speech events.

    States: SILENCE -> SPEECH -> (trailing silence) -> SILENCE.

    Rules:
    * speech starts when probability >= threshold;
    * speech ends after ``silence_duration`` seconds of silence;
    * blips shorter than ``minimum_speech_duration`` are ignored as noise;
    * ``maximum_duration`` force-ends the utterance.
    """

    def __init__(
        self,
        frame_duration_s: float = 0.032,
        silence_duration: float = 0.8,
        minimum_speech_duration: float = 0.3,
        maximum_duration: float = 60.0,
        sensitivity: float = 0.5,
        on_speech_start: Callable[[], None] | None = None,
        on_speech_end: Callable[[float], None] | None = None,
    ) -> None:
        self.frame_duration_s = frame_duration_s
        self.silence_duration = silence_duration
        self.minimum_speech_duration = minimum_speech_duration
        self.maximum_duration = maximum_duration
        self.sensitivity = sensitivity
        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end

        self._in_speech = False
        self._speech_started_at: float | None = None
        self._silence_since: float | None = None
        self._last_timestamp: float | None = None

    # -------------------------------------------------------------- config

    @property
    def threshold(self) -> float:
        # Higher sensitivity -> lower threshold -> more aggressive detection.
        return max(0.2, 0.5 - self.sensitivity * 0.4)

    # ---------------------------------------------------------------- feed

    def feed(self, probability: float, timestamp: float | None = None) -> bool:
        """Feed one frame's probability. Returns True when an utterance
        completes (speech end or maximum duration)."""
        ts = timestamp if timestamp is not None else time.monotonic()
        self._last_timestamp = ts
        is_speech = probability >= self.threshold

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._speech_started_at = ts
                self._silence_since = None
                if self.on_speech_start:
                    self.on_speech_start()
            return False

        # In speech: track trailing silence.
        if is_speech:
            self._silence_since = None
        else:
            if self._silence_since is None:
                self._silence_since = ts

        # Maximum duration always ends the utterance.
        if self._speech_started_at is not None and ts - self._speech_started_at >= self.maximum_duration:
            return self._end_speech(ts)

        # Trailing silence ends the utterance.
        if self._silence_since is not None and ts - self._silence_since >= self.silence_duration:
            return self._end_speech(ts)

        return False

    def reset(self) -> None:
        self._in_speech = False
        self._speech_started_at = None
        self._silence_since = None
        self._last_timestamp = None

    # ---------------------------------------------------------------- state

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def _end_speech(self, ts: float) -> bool:
        started = self._speech_started_at
        duration = ts - started if started is not None else 0.0
        self._in_speech = False
        self._speech_started_at = None
        self._silence_since = None
        if duration >= self.minimum_speech_duration:
            if self.on_speech_end:
                self.on_speech_end(duration)
            return True
        # Too short to be real speech — treat as noise, stay silent.
        return False
