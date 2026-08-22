"""Tests for the amplitude plumbing: Speaker callback + TTSManager forward."""

import numpy as np
import pytest

from audio.speaker import Speaker


class FakeTtsEngine:
    def is_available(self):
        return True

    def load(self, voice=None):
        pass

    def synthesize(self, text):
        return np.zeros(16, dtype=np.float32), 24000

    def unload(self):
        pass

    @property
    def display_name(self):
        return "fake"


def test_emit_amplitude_computes_rms_and_clamps():
    s = Speaker()
    seen = []
    s.on_amplitude = seen.append

    silence = np.zeros(100, dtype=np.float32)
    loud = np.full(100, 2.0, dtype=np.float32)   # RMS 2.0 -> clamped to 1.0
    quiet = np.full(100, 0.25, dtype=np.float32)

    s._emit_amplitude(silence)
    s._emit_amplitude(loud)
    s._emit_amplitude(quiet)

    assert seen[0] == 0.0
    assert seen[1] == 1.0
    assert abs(seen[2] - 0.25) < 1e-6


def test_emit_amplitude_without_callback_is_safe():
    s = Speaker()
    s._emit_amplitude(np.ones(10, dtype=np.float32))  # must not raise


def test_tts_manager_forwards_speaker_amplitude():
    from tts.base import TTSManager

    speaker = Speaker()
    manager = TTSManager(FakeTtsEngine(), speaker)
    # The manager wired itself as the speaker's amplitude receiver.
    assert speaker.on_amplitude is not None

    received = []
    manager.on_amplitude = lambda level: received.append(level)
    speaker._emit_amplitude(np.full(8, 0.5, dtype=np.float32))
    assert len(received) == 1
    assert abs(received[0] - 0.5) < 1e-6


def test_broken_amplitude_callback_does_not_break_playback_path():
    s = Speaker()

    def boom(_level):
        raise RuntimeError("boom")

    s.on_amplitude = boom
    s._emit_amplitude(np.ones(4, dtype=np.float32))  # swallowed internally


def test_character_config_defaults(tmp_path):
    from app.config import Settings

    settings = Settings(path=tmp_path / "config.json")
    assert settings.get("character.enabled") is True
    assert settings.get("character.scale") == 1.0
    assert settings.get("character.offset") == [0, -200]
