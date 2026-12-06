"""Detect whether some application is playing audio (music, video, a call).

The Live2D avatar uses this to dance when music is on. Detection is cheap and
privacy-safe: it listens to a Windows loopback capture device ("Stereo Mix",
"What U Hear") and keeps only a loudness value — no audio is buffered or
written anywhere.

Everything here is optional: a machine without such a device reports "not
playing" forever, and every failure path degrades silently.
"""

from __future__ import annotations

import threading
import time

from utils.logging import get_logger

log = get_logger("output_monitor")

# Capture devices that mirror what the speakers are playing.
_DEVICE_HINTS = ("stereo mix", "what u hear", "loopback", "output mix",
                 "wave out mix")

# RMS above which the output counts as sounding. Speech and music both clear
# this easily; idle noise floors sit far below it.
_ACTIVE_LEVEL = 0.008


class OutputActivityMonitor:
    """Reports whether the system is currently sounding at a usable level.

    ``is_active()`` is a state machine over the streamed loudness: it needs
    :attr:`ACTIVE_AFTER` seconds of continuous sound to turn on (so a single
    notification beep does not start a dance) and ``IDLE_AFTER`` seconds of
    silence to turn off (so gaps between tracks do not stop it).
    """

    ACTIVE_AFTER = 3.0
    IDLE_AFTER = 2.5

    def __init__(self) -> None:
        self._stream = None
        self._level = 0.0
        self._last_loud = 0.0
        self._loud_since = 0.0
        self._active = False
        self._disabled = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle

    @property
    def available(self) -> bool:
        return self._stream is not None

    def start(self) -> bool:
        """Open the loopback stream. Idempotent; never raises."""
        if self._stream is not None or self._disabled:
            return self._stream is not None
        try:
            import sounddevice as sd  # type: ignore

            device = self._find_loopback_device(sd)
            if device is None:
                self._disabled = True
                log.info("No loopback capture device — music detection off")
                return False
            for rate in (44100, 48000):
                try:
                    stream = sd.InputStream(device=device, channels=1,
                                            samplerate=rate, blocksize=2048,
                                            callback=self._on_audio)
                    stream.start()
                except Exception as exc:  # noqa: BLE001 - any backend error
                    log.debug("Loopback %s Hz failed: %s", rate, exc)
                    continue
                self._stream = stream
                log.info("Music detection listening on device %s (%s Hz)",
                         device, rate)
                return True
        except Exception as exc:  # noqa: BLE001 - sounddevice missing/broken
            log.debug("Output monitor unavailable: %s", exc)
        self._disabled = True
        return False

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        self._active = False
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    @staticmethod
    def _find_loopback_device(sd):
        try:
            devices = sd.query_devices()
        except Exception:
            return None
        for index, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) < 1:
                continue
            name = str(dev.get("name", "")).lower()
            if any(hint in name for hint in _DEVICE_HINTS):
                return index
        return None

    # ------------------------------------------------------------- sampling

    def _on_audio(self, indata, frames, time_info, status) -> None:
        try:
            import numpy as np

            block = np.asarray(indata, dtype=np.float32).reshape(-1)
            level = float(np.sqrt(np.mean(np.square(block))))
        except Exception:
            return
        with self._lock:
            self._level = level

    @property
    def level(self) -> float:
        with self._lock:
            return self._level

    def is_active(self) -> bool:
        """True while something has been sounding for a few seconds."""
        if self._stream is None:
            return False
        now = time.monotonic()
        loud = self.level >= _ACTIVE_LEVEL
        if loud:
            self._last_loud = now
            if not self._active and not self._loud_since:
                self._loud_since = now
            if not self._active and now - self._loud_since >= self.ACTIVE_AFTER:
                self._active = True
                log.info("System audio detected — music mode on")
        else:
            self._loud_since = 0.0
            if self._active and now - self._last_loud >= self.IDLE_AFTER:
                self._active = False
                log.info("System audio stopped — music mode off")
        return self._active
