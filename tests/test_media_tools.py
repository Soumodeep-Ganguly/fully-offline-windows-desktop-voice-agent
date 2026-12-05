"""Tests for media/volume tools — the key sender is faked, no hardware."""

import tools.media as media
from tools.registry import ToolContext, ToolRegistry


def make_registry():
    registry = ToolRegistry(ToolContext())
    for tool in media.build_tools():
        registry.register(tool)
    return registry


def test_media_control_taps_the_right_key(monkeypatch):
    tapped = []
    monkeypatch.setattr(media, "_tap_key", tapped.append)
    registry = make_registry()

    assert registry.execute("media_control", {"action": "play_pause"}).success
    assert registry.execute("media_control", {"action": "next"}).success
    assert registry.execute("media_control", {"action": "mute"}).success
    assert tapped == [0xB3, 0xB0, 0xAD]


def test_media_control_accepts_friendly_aliases(monkeypatch):
    tapped = []
    monkeypatch.setattr(media, "_tap_key", tapped.append)
    registry = make_registry()

    assert registry.execute("media_control", {"action": "skip"}).success
    assert registry.execute("media_control", {"action": "louder"}).success
    assert tapped == [0xB0, 0xAF]


def test_media_control_rejects_unknown_action(monkeypatch):
    monkeypatch.setattr(media, "_tap_key", lambda vk: None)
    result = make_registry().execute("media_control", {"action": "rewind"})
    assert result.success is False
    assert "unknown media action" in result.output.lower()


def test_media_control_survives_send_failure(monkeypatch):
    def boom(_vk):
        raise RuntimeError("no input desktop")

    monkeypatch.setattr(media, "_tap_key", boom)
    result = make_registry().execute("media_control", {"action": "stop"})
    assert result.success is False
    assert "no input desktop" in result.output
