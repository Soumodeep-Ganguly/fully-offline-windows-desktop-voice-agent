"""AudioManager — owns capture, buffering, and the VAD listener.

Two listening modes:
* push_to_talk — capture while the hotkey is held; utterance ends on release;
* auto_stop    — VAD detects speech end (default ~800 ms silence) or the
                  maximum recording duration.

Captured audio is accumulated as float32 mono at 16 kHz and delivered to
``on_utterance`` on a worker thread. By default nothing is written to disk
(debug recordings are opt-in).
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from audio.microphone import Microphone, MicrophoneError
from vad.base import SpeechActivityDetector, VADEngine


class AudioManager:
    def __init__(
        self,
        microphone: Microphone,
        vad: VADEngine | None = None,
        settings=None,
        debug_recording: bool = False,
        recordings_dir=None,
    ) -> None:
        self.microphone = microphone
        self.vad = vad
        self.settings = settings
        self.debug_recording = debug_recording
        self.recordings_dir = recordings_dir

        self.on_utterance: Callable[[np.ndarray, int], None] | None = None
        self.on_speech_state: Callable[[bool], None] | None = None
        self.on_error: Callable[[str], None] | None = None

        self._buffer: list[np.ndarray] = []
        self._buffer_lock = threading.Lock()
        self._mode: str | None = None
        self._started_at: float = 0.0
        self._detector: SpeechActivityDetector | None = None
        self._active = threading.Event()
        self._stop_requested = False
        self._worker: threading.Thread | None = None

    # ------------------------------------------------------------ listening

    def start_listening(self, mode: str = "auto_stop") -> None:
        """mode: 'push_to_talk' or 'auto_stop'."""
        if self._active.is_set():
            return
        self._mode = mode
        self._stop_requested = False
        with self._buffer_lock:
            self._buffer = []
        self._started_at = time.monotonic()
        self._setup_detector()
        self._active.set()
        self._worker = threading.Thread(target=self._capture_loop, name="audio-manager", daemon=True)
        self._worker.start()

    def ensure_mode(self, mode: str) -> None:
        """Upgrade the running capture session to another mode without
        restarting the microphone.

        CTRL+WIN+SPACE fires the push-to-talk press (CTRL+WIN) before the
        auto-stop trigger (SPACE), so when auto-stop arrives the mic is
        already capturing — switch the session instead of ignoring it.
        """
        if not self._active.is_set():
            self.start_listening(mode)
            return
        self._mode = mode
        if mode == "auto_stop" and self._detector is None:
            self._setup_detector()

    @property
    def mode(self) -> str | None:
        return self._mode

    def _setup_detector(self) -> None:
        self._detector = None
        if self.vad is not None and self.vad.is_available():
            try:
                self.vad.load()
                silence = float(self.settings.get("voice_input.silence_duration", 0.8)) if self.settings else 0.8
                min_speech = float(self.settings.get("voice_input.minimum_speech_duration", 0.3)) if self.settings else 0.3
                max_dur = float(self.settings.get("voice_input.maximum_recording_duration", 60)) if self.settings else 60
                sensitivity = float(self.settings.get("voice_input.vad_sensitivity", 0.5)) if self.settings else 0.5
                self._detector = SpeechActivityDetector(
                    frame_duration_s=self.microphone.FRAME_SIZE / self.microphone.sample_rate,
                    silence_duration=silence,
                    minimum_speech_duration=min_speech,
                    maximum_duration=max_dur,
                    sensitivity=sensitivity,
                    on_speech_start=lambda: self._notify_speech(True),
                    on_speech_end=lambda _d: self._auto_stop_utterance(),
                )
            except Exception:
                self._detector = None

    def stop_listening(self) -> None:
        """End capture (push-to-talk release). Finalizes the utterance."""
        self._stop_requested = True

    def cancel(self) -> None:
        """Discard capture without producing an utterance (interruption/error)."""
        self._stop_requested = True
        with self._buffer_lock:
            self._buffer = []
        self._notify_speech(False)

    # ------------------------------------------------------------- internals

    def _notify_speech(self, speaking: bool) -> None:
        if self.on_speech_state:
            try:
                self.on_speech_state(speaking)
            except Exception:
                pass

    def _capture_loop(self) -> None:
        try:
            self.microphone.start(self._on_frame)
        except MicrophoneError as exc:
            self._active.clear()
            if self.on_error:
                self.on_error(str(exc))
            return

        try:
            while self._active.is_set() and not self._stop_requested:
                # Max-duration safety net for both modes (also covers
                # auto-stop when the VAD is unavailable or no speech ever
                # starts).
                if self.settings is not None:
                    max_dur = float(self.settings.get("voice_input.maximum_recording_duration", 60))
                    if time.monotonic() - self._started_at >= max_dur:
                        break
                time.sleep(0.02)
        finally:
            self.microphone.stop()
            self._active.clear()
            self._notify_speech(False)
            # Finalize whatever was captured on every exit path (release,
            # max duration, VAD end). Safe to run even when the VAD already
            # finalized — an empty buffer is a no-op.
            self._finalize()

    def _on_frame(self, frame: np.ndarray) -> None:
        if not self._active.is_set():
            return
        with self._buffer_lock:
            self._buffer.append(frame)
        if self._detector is not None and self._mode == "auto_stop":
            try:
                prob = self.vad.probability(frame)
                self._detector.feed(prob)
            except Exception:
                pass

    def _auto_stop_utterance(self) -> None:
        # VAD detected speech end — let the capture loop wind down; the
        # finally block stops the microphone and finalizes the utterance.
        # (Calling microphone.stop() from the VAD callback thread could
        # deadlock the sounddevice audio thread.)
        self._stop_requested = True

    def _finalize(self) -> None:
        with self._buffer_lock:
            audio = np.concatenate(self._buffer) if self._buffer else np.zeros(0, dtype=np.float32)
            self._buffer = []
        if self._detector is not None:
            self._detector.reset()
        if len(audio) == 0:
            return
        if self.debug_recording and self.recordings_dir is not None:
            self._save_debug(audio)
        if self.on_utterance:
            try:
                self.on_utterance(audio, self.microphone.sample_rate)
            except Exception:
                pass

    def _save_debug(self, audio: np.ndarray) -> None:
        try:
            import wave

            self.recordings_dir.mkdir(parents=True, exist_ok=True)
            path = self.recordings_dir / f"utterance-{int(time.time())}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(self.microphone.sample_rate)
                wav.writeframes((audio * 32767).astype(np.int16).tobytes())
        except Exception:
            pass
