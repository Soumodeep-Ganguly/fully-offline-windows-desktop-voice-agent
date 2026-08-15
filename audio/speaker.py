"""Speaker output using sounddevice.

Playback is non-blocking (an output stream is fed from a producer thread).
``stop()`` aborts immediately so hotkey interruption works naturally.
"""

from __future__ import annotations

import queue
import threading

import numpy as np


class Speaker:
    def __init__(self, sample_rate: int = 24000, device: str | None = None) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None
        self._playing = threading.Event()

    def list_devices(self) -> list[dict]:
        try:
            import sounddevice as sd  # type: ignore
        except Exception:
            return []
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            if dev.get("max_output_channels", 0) > 0:
                devices.append({"index": i, "name": dev.get("name", ""), "channels": dev["max_output_channels"]})
        return devices

    def _resolve_device_index(self) -> int | None:
        if not self.device:
            return None
        try:
            import sounddevice as sd  # type: ignore

            for i, dev in enumerate(sd.query_devices()):
                if dev.get("name", "") == self.device and dev.get("max_output_channels", 0) > 0:
                    return i
        except Exception:
            return None
        return None

    def play(self, audio: np.ndarray, sample_rate: int | None = None) -> None:
        """Queue audio for playback. Returns immediately."""
        if audio is None or len(audio) == 0:
            return
        self._queue.put((np.asarray(audio, dtype=np.float32), sample_rate or self.sample_rate))
        if self._thread is None or not self._thread.is_alive():
            self._start_worker()

    def _start_worker(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="speaker", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        import sounddevice as sd  # type: ignore

        idx = self._resolve_device_index()
        while not self._stop_event.is_set():
            try:
                audio, rate = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._stop_event.is_set():
                break
            try:
                self._playing.set()
                with sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                     device=idx) as stream:
                    stream.write(audio)
            except Exception:
                pass
            finally:
                self._playing.clear()

    def is_playing(self) -> bool:
        return self._playing.is_set()

    def stop(self) -> None:
        """Abort playback immediately and discard queued audio."""
        self._stop_event.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._playing.clear()
        if self._stream is not None:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
