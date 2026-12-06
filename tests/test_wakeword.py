"""Tests for wake-word detection: phrase matching, gating, engines, listener.

No microphone, no models: engines are fed synthetic frames and the
transcriber is faked, so the suite stays fast and offline.
"""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from wakeword.detector import (
    DEFAULT_PHRASE,
    ScoreGate,
    WakeGate,
    matches_transcript,
    normalize_text,
    parse_phrases,
)
from wakeword.engines import OpenWakeWordEngine, WhisperWakeEngine, build_engine
from wakeword.listener import WakeListener

FRAME = 512          # 32 ms at 16 kHz, same as Microphone.FRAME_SIZE
FRAME_S = 0.032


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ------------------------------------------------------------------ phrases


def test_normalize_text_drops_punctuation_and_case():
    assert normalize_text("Hey,  LUNA!") == "hey luna"
    assert normalize_text("") == ""


def test_phrase_matching_is_whole_word_only():
    assert matches_transcript("Hey, Luna!", "hey luna")
    assert matches_transcript("okay hey luna what's the time", "hey luna")
    assert not matches_transcript("they lunar eclipse", "hey luna")
    assert not matches_transcript("luna", "hey luna")
    assert not matches_transcript("", "hey luna")


def test_parse_phrases_accepts_strings_lists_and_keeps_a_default():
    assert parse_phrases("hey luna, okay computer") == ["hey luna", "okay computer"]
    assert parse_phrases(["Hey Luna"]) == ["hey luna"]
    assert parse_phrases(None) == [DEFAULT_PHRASE]
    assert parse_phrases("  ,  ") == [DEFAULT_PHRASE]


# -------------------------------------------------------------------- gates


def test_wake_gate_cooldown():
    clock = FakeClock()
    gate = WakeGate(cooldown_s=3.0, clock=clock)
    assert gate.try_fire() is True
    assert gate.try_fire() is False       # immediately after
    clock.advance(2.9)
    assert gate.try_fire() is False
    clock.advance(0.2)
    assert gate.try_fire() is True


def test_score_gate_needs_confirmation_frames():
    clock = FakeClock()
    gate = ScoreGate(threshold=0.5, confirm_frames=3, cooldown_s=1.0, clock=clock)
    assert gate.feed(0.9) is False       # one frame is not enough
    assert gate.feed(0.9) is False
    assert gate.feed(0.9) is True        # mean of three >= threshold
    assert gate.feed(0.9) is False       # cooldown


def test_score_gate_ignores_noise_spikes():
    gate = ScoreGate(threshold=0.6, confirm_frames=3)
    assert gate.feed(0.99) is False
    assert gate.feed(0.01) is False
    assert gate.feed(0.01) is False      # mean 0.34 -> below threshold


# ------------------------------------------------------------------ engines


def speech_frames(seconds: float, amplitude: float = 0.3) -> list:
    count = max(1, int(round(seconds / FRAME_S)))
    return [np.full(FRAME, amplitude, dtype=np.float32) for _ in range(count)]


def silence_frames(seconds: float) -> list:
    count = max(1, int(round(seconds / FRAME_S)))
    return [np.zeros(FRAME, dtype=np.float32) for _ in range(count)]


def feed(engine, frames) -> bool:
    fired = False
    for frame in frames:
        if engine.accept(frame):
            fired = True
    return fired


def make_whisper_engine(transcript: str, cooldown_s: float = 3.0):
    seen = []

    def transcribe(audio):
        seen.append(audio)
        return transcript

    engine = WhisperWakeEngine("hey luna", transcribe=transcribe,
                               cooldown_s=cooldown_s)
    return engine, seen


def test_whisper_engine_fires_on_matching_speech():
    engine, seen = make_whisper_engine("Hey Luna, what's the weather?")
    frames = speech_frames(1.0) + silence_frames(0.6)
    assert feed(engine, frames) is True
    assert seen, "candidate clip was never transcribed"
    assert "hey luna" in engine.last_transcript.lower()


def test_whisper_engine_ignores_other_speech():
    engine, seen = make_whisper_engine("Open notepad please.")
    assert feed(engine, speech_frames(1.0) + silence_frames(0.6)) is False
    assert seen                 # it did transcribe — just no match


def test_whisper_engine_respects_cooldown():
    engine, _ = make_whisper_engine("hey luna", cooldown_s=999.0)
    clip = speech_frames(1.0) + silence_frames(0.6)
    assert feed(engine, clip) is True
    assert feed(engine, clip) is False       # same phrase again too soon


def test_whisper_engine_survives_transcribe_errors():
    errors = []

    def boom(_audio):
        raise RuntimeError("whisper not loaded")

    engine = WhisperWakeEngine("hey luna", transcribe=boom,
                               on_error=errors.append)
    assert feed(engine, speech_frames(1.0) + silence_frames(0.6)) is False
    assert errors and "whisper not loaded" in errors[0]


def test_whisper_engine_is_available_with_a_transcriber():
    engine, _ = make_whisper_engine("hey luna")
    assert engine.is_available() is True


def test_build_engine_selects_backend(tmp_path):
    whisper = build_engine("whisper", "hey luna", transcribe=lambda audio: "")
    assert isinstance(whisper, WhisperWakeEngine)

    oww = build_engine("openwakeword", "hey luna", models_dir=tmp_path)
    assert isinstance(oww, OpenWakeWordEngine)
    assert oww.model_path is None            # no model file installed


def test_openwakeword_without_package_is_unavailable():
    pytest.importorskip("wakeword")          # local package always exists
    oww = OpenWakeWordEngine("hey luna")
    if oww.is_available():
        pytest.skip("openwakeword is installed here")
    # accept() must degrade gracefully instead of raising.
    assert oww.accept(np.zeros(FRAME, dtype=np.float32)) is False


# ----------------------------------------------------------------- listener


class FakeEngine:
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0
        self.fire = False

    def is_available(self):
        return True

    def load(self):
        pass

    def accept(self, frame):
        self.calls += 1
        return self.fire

    def reset(self):
        pass


class FakeMic:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.started = False
        self.callback = None

    def start(self, on_frame):
        if self.fail:
            raise RuntimeError("device busy")
        self.callback = on_frame
        self.started = True

    def stop(self):
        self.started = False


def test_listener_processes_frames_and_pauses_after_firing():
    engine = FakeEngine()
    wakes = []
    listener = WakeListener(engine, microphone=FakeMic(),
                            on_wake=lambda: wakes.append(True))
    assert listener.start() is True
    try:
        frame = np.zeros(FRAME, dtype=np.float32)
        assert listener._process(frame) is False
        assert engine.calls == 1

        engine.fire = True
        assert listener._process(frame) is True
        assert wakes == [True]
        assert listener.paused is True       # no double triggers

        assert listener._process(frame) is False
        listener.resume()
        assert listener.paused is False
        engine.fire = False
        assert listener._process(frame) is False
    finally:
        listener.stop()
    assert listener.running is False


def test_listener_reports_microphone_failure():
    errors = []
    listener = WakeListener(FakeEngine(), microphone=FakeMic(fail=True),
                            on_error=errors.append)
    assert listener.start() is False
    assert listener.running is False
    assert errors and "device busy" in errors[0]


def test_pause_releases_the_microphone_and_resume_reopens_it():
    mic = FakeMic()
    listener = WakeListener(FakeEngine(), microphone=mic)
    assert listener.start() is True
    try:
        assert mic.started is True
        listener.pause()
        assert mic.started is False      # device handed back to the pipeline
        listener.resume()
        assert mic.started is True
        assert listener.paused is False
    finally:
        listener.stop()
    assert mic.started is False


def test_listener_drops_frames_while_paused():
    mic = FakeMic()
    engine = FakeEngine()
    listener = WakeListener(engine, microphone=mic)
    listener.start()
    try:
        listener.pause()
        mic.callback(np.zeros(FRAME, dtype=np.float32))
        assert listener._queue.empty()
        listener.resume()
        mic.callback(np.zeros(FRAME, dtype=np.float32))
        assert not listener._queue.empty()
    finally:
        listener.stop()


# ---------------------------------------------------------------- settings


# --------------------------------------------------------------- app wiring


def _app_stub(**kwargs):
    from app.application import VoiceAgentApplication

    defaults = dict(
        _shutting_down=False,
        _voice_enabled=True,
        wake_listener=SimpleNamespace(pause=lambda: None, resume=lambda: None),
        # Default-returning settings: barge-in is on (its default is True).
        settings=SimpleNamespace(get=lambda key, default=None: default),
    )
    defaults.update(kwargs)
    stub = SimpleNamespace(**defaults)
    # Bind the real helper so the settings lookups run for real.
    stub._wake_barge_in_enabled = MethodType(
        VoiceAgentApplication._wake_barge_in_enabled, stub)
    return stub


def test_listener_runs_while_idle_and_during_speech_only():
    from app.application import VoiceAgentApplication

    class FakeListener:
        def __init__(self):
            self.paused = 0
            self.resumed = 0

        def pause(self):
            self.paused += 1

        def resume(self):
            self.resumed += 1

    listener = FakeListener()
    app = _app_stub(wake_listener=listener)
    VoiceAgentApplication._sync_wake_word_state(app, "IDLE")
    assert (listener.resumed, listener.paused) == (1, 0)

    # Barge-in: the listener stays live while the assistant speaks.
    VoiceAgentApplication._sync_wake_word_state(app, "SPEAKING")
    assert (listener.resumed, listener.paused) == (2, 0)

    for state in ("LISTENING", "TRANSCRIBING", "THINKING"):
        VoiceAgentApplication._sync_wake_word_state(app, state)
    assert listener.paused == 3 and listener.resumed == 2

    app._voice_enabled = False          # muted: never resume
    VoiceAgentApplication._sync_wake_word_state(app, "IDLE")
    assert listener.resumed == 2
    assert listener.paused == 4


def test_barge_in_off_keeps_listener_paused_while_speaking():
    from app.application import VoiceAgentApplication

    class FakeListener:
        def __init__(self):
            self.actions = []

        def pause(self):
            self.actions.append("pause")

        def resume(self):
            self.actions.append("resume")

    def settings_get(key, default=None):
        return False if key == "wakeword.interrupt_while_speaking" else default

    listener = FakeListener()
    app = _app_stub(wake_listener=listener,
                    settings=SimpleNamespace(get=settings_get))
    VoiceAgentApplication._sync_wake_word_state(app, "SPEAKING")
    assert listener.actions == ["pause"]
    VoiceAgentApplication._sync_wake_word_state(app, "IDLE")
    assert listener.actions == ["pause", "resume"]


def test_detected_phrase_starts_an_auto_stop_session():
    from app.application import VoiceAgentApplication

    calls = []
    app = _app_stub(
        state=type("S", (), {"is_in": lambda self, state: False})(),
        wake_listener=type("L", (), {"pause": lambda self: calls.append("pause")})(),
        _wake_phrase=lambda: "hey luna",
        _interrupt_speech=lambda: calls.append("interrupt"),
        _start_listening=lambda mode: calls.append(mode),
    )
    VoiceAgentApplication._on_wake_ui(app)
    assert calls == ["pause", "interrupt", "auto_stop"]



def test_wake_phrase_interrupts_speech_as_barge_in():
    from app.application import VoiceAgentApplication

    calls = []
    speaking = type("S", (), {"is_in": lambda self, state: state == "SPEAKING"})()
    app = _app_stub(
        state=speaking,
        wake_listener=type("L", (), {"pause": lambda self: calls.append("pause")})(),
        _wake_phrase=lambda: "hey luna",
        _interrupt_speech=lambda: calls.append("interrupt"),
        _start_listening=lambda mode: calls.append(mode),
    )
    VoiceAgentApplication._on_wake_ui(app)
    assert calls == ["pause", "interrupt", "auto_stop"]


def test_barge_in_off_ignores_the_phrase_while_speaking():
    from app.application import VoiceAgentApplication

    calls = []

    def settings_get(key, default=None):
        return False if key == "wakeword.interrupt_while_speaking" else default

    app = _app_stub(
        state=type("S", (), {"is_in": lambda self, state: state == "SPEAKING"})(),
        settings=SimpleNamespace(get=settings_get),
        _start_listening=lambda mode: calls.append(mode),
    )
    VoiceAgentApplication._on_wake_ui(app)
    assert calls == []


def test_detected_phrase_is_ignored_while_muted():
    from app.application import VoiceAgentApplication

    calls = []
    app = _app_stub(_voice_enabled=False,
                    _start_listening=lambda mode: calls.append(mode))
    VoiceAgentApplication._on_wake_ui(app)
    assert calls == []


def test_saving_settings_rearms_the_listener():
    from app.application import VoiceAgentApplication

    calls = []

    def settings_get(key, default=None):
        return True if key == "wakeword.enabled" else default

    app = _app_stub(
        settings=SimpleNamespace(get=settings_get),
        tray=SimpleNamespace(act_wake_word=SimpleNamespace(
            setChecked=lambda value: calls.append(("check", value)))),
        _stop_wake_word=lambda: calls.append("stop"),
        _start_wake_word=lambda: calls.append("start"),
    )
    VoiceAgentApplication._apply_wake_word_settings(app)
    assert calls == [("check", True), "stop", "start"]


def test_saving_settings_stops_listening_when_disabled():
    from app.application import VoiceAgentApplication

    calls = []
    app = _app_stub(
        settings=SimpleNamespace(get=lambda key, default=None: False),
        tray=SimpleNamespace(act_wake_word=SimpleNamespace(
            setChecked=lambda value: calls.append(("check", value)))),
        _stop_wake_word=lambda: calls.append("stop"),
        _start_wake_word=lambda: calls.append("start"),
    )
    VoiceAgentApplication._apply_wake_word_settings(app)
    assert calls == [("check", False), "stop"]


def test_rename_rearms_the_listener_and_labels():
    from app.application import VoiceAgentApplication

    calls = []
    app = SimpleNamespace(
        settings=SimpleNamespace(agent_name="Max", wake_phrase="Hey Max"),
        _update_tray_tooltip=lambda: calls.append("tooltip"),
        _apply_wake_word_settings=lambda: calls.append("wake"),
        _apply_mobile_settings=lambda: calls.append("mobile"),
    )
    app._wake_phrase = MethodType(VoiceAgentApplication._wake_phrase, app)
    VoiceAgentApplication._on_agent_renamed(app)
    assert calls == ["tooltip", "wake", "mobile"]


def test_wake_phrase_comes_from_the_assistant_name():
    from app.application import VoiceAgentApplication

    app = SimpleNamespace(settings=SimpleNamespace(wake_phrase="Hey Max"))
    assert VoiceAgentApplication._wake_phrase(app) == "Hey Max"


def test_wakeword_defaults_are_off(tmp_path):
    from app.config import Settings

    settings = Settings(path=tmp_path / "config.json")
    assert settings.get("wakeword.enabled") is False
    assert settings.get("wakeword.engine") == "whisper"
    assert settings.get("wakeword.cooldown_s") == 3.0


def test_phrase_is_hey_plus_the_assistant_name():
    from wakeword.detector import DEFAULT_PHRASE, phrase_for_name

    assert phrase_for_name("Luna") == "Hey Luna"
    assert phrase_for_name("  Tony   Stark ") == "Hey Tony Stark"
    assert phrase_for_name("") == DEFAULT_PHRASE
    assert phrase_for_name(None) == DEFAULT_PHRASE


def test_wake_phrase_follows_a_rename_and_is_not_stored(tmp_path):
    from app.config import Settings

    settings = Settings(path=tmp_path / "config.json")
    assert settings.wake_phrase == "Hey Luna"

    settings.set("general.agent_name", "Max")
    settings.save()
    assert settings.wake_phrase == "Hey Max"
    # Nothing to keep in sync: the phrase is derived, never persisted.
    assert "phrase" not in settings.get("wakeword", {})
    assert "phrase" not in Settings(path=tmp_path / "config.json").get("wakeword", {})


def test_legacy_saved_phrase_is_dropped_and_ignored(tmp_path):
    import json

    from app.config import Settings

    path = tmp_path / "config.json"
    path.write_text(json.dumps({
        "general": {"agent_name": "Nova"},
        "wakeword": {"phrase": "okay computer"},
    }), encoding="utf-8")

    settings = Settings(path=path)
    assert settings.wake_phrase == "Hey Nova"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "phrase" not in saved["wakeword"]
