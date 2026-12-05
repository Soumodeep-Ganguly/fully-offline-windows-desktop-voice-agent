"""Continuous wake-word listening on the microphone.

One background stream, one worker thread: audio callbacks only enqueue
frames; the worker feeds them to the engine so a model never runs on the
sounddevice thread. Pausing (whenever the assistant is not IDLE) closes the
stream, so the main capture pipeline always gets the device to itself and the
assistant never transcribes its own speech.

The microphone is injectable, and ``_process()`` is separate from the thread,
so the whole behaviour is testable without audio hardware.
"""

from __future__ import annotations

import queue
import threading

from utils.logging import get_logger

log = get_logger("wakeword")


class WakeListener:
    def __init__(self, engine, microphone=None, on_wake=None, on_error=None,
                 queue_size: int = 32) -> None:
        self.engine = engine
        self._microphone = microphone
        self.on_wake = on_wake
        self.on_error = on_error
        self._queue: queue.Queue = queue.Queue(maxsize=max(4, queue_size))
        self._running = False
        self._paused = threading.Event()
        self._stream_open = False
        self._worker: threading.Thread | None = None
        self._errors = 0

    # --------------------------------------------------------------- control

    @property
    def running(self) -> bool:
        return self._running

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def start(self) -> bool:
        if self._running:
            return True
        if self._microphone is None:
            from audio.microphone import Microphone

            self._microphone = Microphone()
        try:
            self.engine.load()
        except Exception as exc:  # noqa: BLE001 - engine may load lazily
            log.warning("wake engine load deferred: %s", exc)
        self._running = True
        self._paused.clear()
        if not self._open_stream():
            self._running = False
            return False
        self._worker = threading.Thread(target=self._run, name="wake-listener",
                                        daemon=True)
        self._worker.start()
        log.info("wake word listening (%s)", getattr(self.engine, "name", "?"))
        return True

    def stop(self) -> None:
        self._running = False
        self._close_stream()
        worker, self._worker = self._worker, None
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.0)
        self._drain()
        log.info("wake word listener stopped")

    def pause(self) -> None:
        """Stop listening and release the microphone for the main pipeline."""
        self._paused.set()
        self._drain()
        self._close_stream()

    def resume(self) -> None:
        if not self._running or not self._paused.is_set():
            return
        if not self._open_stream():
            return          # stay paused; the error was already reported
        self._drain()
        self._paused.clear()

    # ---------------------------------------------------------------- stream

    def _open_stream(self) -> bool:
        if self._stream_open:
            return True
        try:
            self._microphone.start(self._on_frame)
        except Exception as exc:  # noqa: BLE001 - no mic / device busy
            self._report_error(str(exc))
            return False
        self._stream_open = True
        return True

    def _close_stream(self) -> None:
        if not self._stream_open or self._microphone is None:
            return
        try:
            self._microphone.stop()
        except Exception:  # noqa: BLE001
            pass
        self._stream_open = False

    # -------------------------------------------------------------- internal

    def _drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def _on_frame(self, frame) -> None:
        # Called on the sounddevice audio thread: enqueue and return.
        if not self._running or self._paused.is_set():
            return
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            pass          # a busy worker must never block audio

    def _run(self) -> None:
        while self._running:
            try:
                frame = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            self._process(frame)

    def _process(self, frame) -> bool:
        """Feed one frame; True when the wake word fired."""
        if self._paused.is_set() or not self._running:
            return False
        try:
            fired = bool(self.engine.accept(frame))
        except Exception as exc:  # noqa: BLE001 - keep listening, report once
            self._errors += 1
            if self._errors == 1:
                log.warning("wake engine error: %s", exc)
                self._report_error(str(exc))
            return False
        if not fired:
            return False
        # Stay paused until the application explicitly resumes, so the same
        # phrase cannot trigger twice while listening starts up.
        self._paused.set()
        if self.on_wake:
            try:
                self.on_wake()
            except Exception:  # noqa: BLE001
                log.exception("wake callback failed")
        return True

    def _report_error(self, message: str) -> None:
        if self.on_error:
            try:
                self.on_error(message)
            except Exception:  # noqa: BLE001
                pass
