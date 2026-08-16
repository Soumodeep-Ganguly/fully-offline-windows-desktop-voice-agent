"""Whisper STT using faster-whisper.

Deliberately uses faster-whisper (CTranslate2) instead of openai-whisper +
torch: int8 CPU inference with a much smaller RAM footprint, which matters on
a 16 GB machine. Default model: small (configurable: tiny/base/small/medium).

The model weights are cached by huggingface-hub on first load — that is a
one-time, user-consented download at setup time; after that, operation is
fully offline.
"""

from __future__ import annotations

import os

import numpy as np

from stt.base import STTEngine

SUPPORTED_MODELS = ("tiny", "base", "small", "medium")

_HEAVY_WARNING = {
    "medium": "The 'medium' Whisper model is heavy for CPU transcription and "
    "may be slow on this machine. Prefer 'small'.",
}


class WhisperEngine(STTEngine):
    def __init__(self, model: str = "small", language: str = "en",
                 cpu_threads: int = 0, compute_type: str = "int8",
                 local_files_only: bool = False) -> None:
        self.model_name = model if model in SUPPORTED_MODELS else "small"
        self.language = language or None
        self.cpu_threads = cpu_threads
        self.compute_type = compute_type
        # True when the setup flow pre-downloaded the weights — load from the
        # HF cache without touching the network again.
        self.local_files_only = local_files_only
        self._model = None

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except Exception:
            return False

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.is_available():
            raise RuntimeError(
                "faster-whisper is not installed. Use the Setup dialog to "
                "install the STT dependency (requires Internet once)."
            )
        # Quiet the HF symlink warning on Windows — it is harmless and only
        # confuses users during the one-time download.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel  # type: ignore

        threads = self.cpu_threads or 0
        self._model = WhisperModel(
            self.model_name,
            device="cpu",
            compute_type=self.compute_type,
            cpu_threads=threads if threads > 0 else None,
            local_files_only=self.local_files_only,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        if self._model is None:
            self.load()
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        segments, _info = self._model.transcribe(
            audio, language=self.language, beam_size=1, vad_filter=False
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def unload(self) -> None:
        self._model = None

    @property
    def display_name(self) -> str:
        return f"Whisper ({self.model_name})"

    @staticmethod
    def warning_for(model: str) -> str | None:
        return _HEAVY_WARNING.get(model)
