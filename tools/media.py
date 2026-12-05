"""Media and volume tools.

Every action is a single Windows virtual-key tap (the same thing a keyboard's
media buttons send), so these work with whatever player is focused and need
no extra dependency or per-app integration.
"""

from __future__ import annotations

from tools.registry import Tool, ToolContext

# Windows virtual-key codes for the media/volume buttons.
_VK = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "mute": 0xAD,
    "volume_up": 0xAF,
    "volume_down": 0xAE,
}

ACTIONS = tuple(_VK)

_SAID = {
    "play_pause": "Playback toggled.",
    "next": "Skipped ahead.",
    "previous": "Went back.",
    "stop": "Playback stopped.",
    "mute": "Muted.",
    "volume_up": "Volume up.",
    "volume_down": "Volume down.",
}


def _tap_key(vk: int) -> None:
    """Send one key press — kept separate so tests can fake the hardware."""
    from tools.system import _send_key

    _send_key(vk)


def _media_control(action: str, _ctx: ToolContext = None) -> dict:
    from utils.platform import is_windows

    if not is_windows():
        return {"success": False, "output": "Media control is Windows only."}
    key = str(action or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"pause": "play_pause", "play": "play_pause", "playback": "play_pause",
               "skip": "next", "volume": "volume_up", "unmute": "mute",
               "louder": "volume_up", "quieter": "volume_down"}
    key = aliases.get(key, key)
    vk = _VK.get(key)
    if vk is None:
        return {
            "success": False,
            "output": f"Unknown media action '{action}'. Try: {', '.join(ACTIONS)}.",
            "data": {"actions": list(ACTIONS)},
        }
    try:
        _tap_key(vk)
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return {"success": False, "output": f"Could not send media key: {exc}"}
    return {"success": True, "output": _SAID[key], "data": {"action": key}}


def build_tools() -> list:
    return [
        Tool(
            name="media_control",
            description=(
                "Control media playback and system volume: play/pause, next "
                "track, previous track, stop, mute, volume up/down."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(ACTIONS),
                        "description": "Which media/volume key to press",
                    }
                },
                "required": ["action"],
            },
            handler=_media_control,
        ),
    ]
