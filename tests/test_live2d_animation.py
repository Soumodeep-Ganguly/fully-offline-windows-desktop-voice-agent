"""Tests for the parameter-driven Live2D animation (no GL, no model files)."""

import pytest

from ui.live2d_widget import BASE_H, Live2DAnimator

STEP = 1.0 / 40.0


class DummySettings:
    def __init__(self, data=None):
        self.data = data or {}

    def get(self, key, default=None):
        return self.data.get(key, default)


def run(animator: Live2DAnimator, seconds: float) -> list[dict]:
    """Advance the animator, collecting one parameter frame per tick."""
    frames = []
    for _ in range(int(round(seconds / STEP))):
        animator.tick(STEP)
        frames.append(animator.params())
    return frames


def test_avatar_is_shorter_than_the_old_window():
    # Regression: the avatar stood taller than the island at 250 px.
    assert BASE_H <= 210


def test_mouth_opens_while_speaking():
    a = Live2DAnimator()
    a.set_state("SPEAKING")
    a.set_mouth_level(0.3)
    run(a, 0.25)
    assert a.params()["ParamMouthOpenY"] > 0.15


def test_mouth_closes_between_audio_callbacks():
    a = Live2DAnimator()
    a.set_state("SPEAKING")
    a.set_mouth_level(0.5)
    run(a, 0.2)
    open_level = a.params()["ParamMouthOpenY"]
    run(a, 1.0)                       # no further levels arrive
    assert a.params()["ParamMouthOpenY"] < open_level * 0.3


def test_mouth_stays_shut_outside_speaking():
    a = Live2DAnimator()
    a.set_state("LISTENING")
    a.set_mouth_level(1.0)
    run(a, 0.3)
    assert a.params()["ParamMouthOpenY"] == pytest.approx(0.0, abs=1e-6)


def test_lip_sync_sensitivity_slider_changes_mouth_opening():
    def opening(gain: float) -> float:
        a = Live2DAnimator(DummySettings({"character.lip_sync_gain": gain}))
        a.set_state("SPEAKING")
        a.set_mouth_level(0.12)
        run(a, 0.3)
        return a.params()["ParamMouthOpenY"]

    assert opening(2.0) > opening(1.0) > opening(0.5)


def test_cursor_gaze_moves_eyes_and_head():
    a = Live2DAnimator()
    a.set_gaze(1.0, -1.0)             # cursor up and to the right
    run(a, 0.5)
    p = a.params()
    assert p["ParamEyeBallX"] > 0.5
    assert p["ParamEyeBallY"] > 0.2   # looking up
    assert p["ParamAngleX"] > 5.0
    assert p["ParamAngleY"] > 2.0

    a.set_gaze(-1.0, 1.0)
    run(a, 0.5)
    p = a.params()
    assert p["ParamEyeBallX"] < -0.5
    assert p["ParamAngleX"] < -5.0


def test_happy_emotion_smiles():
    a = Live2DAnimator()
    assert a.set_emotion("happy", seconds=10) is True
    run(a, 1.0)
    p = a.params()
    assert p["ParamEyeLSmile"] > 0.5
    assert p["ParamMouthForm"] > 0.4
    assert p["ParamCheek"] > 0.2


def test_unknown_emotion_is_rejected():
    assert Live2DAnimator().set_emotion("furious") is False


def test_listening_and_thinking_raise_different_arms():
    a = Live2DAnimator()
    a.set_state("LISTENING")
    run(a, 1.5)
    listening = a.params()
    a.set_state("THINKING")
    run(a, 1.5)
    thinking = a.params()
    # Listening lifts the right arm, thinking the left one.
    assert listening["ParamArmRA"] > thinking["ParamArmRA"]
    assert thinking["ParamArmLA"] > listening["ParamArmLA"]


def test_dances_in_bursts_only_while_music_plays():
    a = Live2DAnimator()
    a.set_music(True)
    frames = run(a, 60.0)
    assert any(abs(f["ParamBodyAngleZ"]) > 3.0 for f in frames)
    # Bursts, not a permanent dance: some frames rest again.
    resting = [f for f in frames if abs(f["ParamBodyAngleZ"]) < 2.0]
    assert resting


def test_no_dance_without_music():
    a = Live2DAnimator()
    frames = run(a, 30.0)
    assert all(abs(f["ParamBodyAngleZ"]) < 3.0 for f in frames)
    assert a.dance == pytest.approx(0.0, abs=0.05)


def test_gets_bored_and_sits_down_when_left_alone():
    a = Live2DAnimator()
    frames = run(a, 90.0)
    assert a.sit_offset() > 0.9
    # Bored pose: half-lidded eyes and a slumped head.
    assert frames[-1]["ParamEyeLOpen"] < 0.7
    assert frames[-1]["ParamAngleY"] < -3.0


def test_company_makes_it_sit_up_again():
    a = Live2DAnimator()
    run(a, 60.0)
    assert a.sit_offset() > 0.8
    a.set_state("LISTENING")
    run(a, 3.0)
    assert a.sit_offset() < 0.1


def test_speaking_keeps_it_awake():
    a = Live2DAnimator()
    a.set_state("SPEAKING")
    a.set_mouth_level(0.4)
    run(a, 60.0)
    assert a.sit_offset() < 0.2


def test_output_monitor_needs_sustained_audio(monkeypatch):
    """A single notification beep must not start a dance."""
    from audio.output_monitor import OutputActivityMonitor

    m = OutputActivityMonitor()
    m._stream = object()                 # pretend the loopback opened
    clock = [1000.0]
    monkeypatch.setattr("audio.output_monitor.time.monotonic",
                        lambda: clock[0])

    m._level = 0.4
    assert m.is_active() is False        # one loud block isn't enough
    clock[0] += 4.0
    assert m.is_active() is True

    m._level = 0.0
    clock[0] += 1.0
    assert m.is_active() is True         # gaps between tracks stay active
    clock[0] += 3.0
    assert m.is_active() is False


def test_output_monitor_without_device_is_harmless():
    from audio.output_monitor import OutputActivityMonitor

    m = OutputActivityMonitor()
    assert m.is_active() is False
    m.stop()                             # must not raise


def test_eyes_blink():
    a = Live2DAnimator()
    frames = run(a, 12.0)
    assert min(f["ParamEyeLOpen"] for f in frames) < 0.3
    assert max(f["ParamEyeLOpen"] for f in frames) > 0.9
