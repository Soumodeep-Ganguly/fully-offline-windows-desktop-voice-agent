"""System / keyboard / memory tools."""

from __future__ import annotations

import ctypes
import datetime as dt
import json
import re
import time
from ctypes import wintypes

from tools.registry import ToolContext, Tool


# --------------------------------------------------------------- SendInput

_VK = {
    "enter": 0x0D, "tab": 0x09, "space": 0x20, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "delete": 0x2E, "home": 0x24, "end": 0x23,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "pageup": 0x21, "pagedown": 0x22,
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B,
}

_INPUT_KEYBOARD = 1
_INPUT_MOUSE = 0
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_MAX_TEXT = 2000

_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_MIDDLEDOWN = 0x0020
_MOUSEEVENTF_MIDDLEUP = 0x0040
_MOUSEEVENTF_ABSOLUTE = 0x8000
_MOUSEEVENTF_VIRTUALDESK = 0x4000

# Shortcuts that close apps, lock the PC, or open system-level menus: they
# bypass the confirmation path used by close_application/lock_workstation.
_BLOCKED_COMBOS = {
    frozenset(("alt", "f4")),
    frozenset(("ctrl", "w")),
    frozenset(("ctrl", "shift", "w")),
    frozenset(("win", "l")),
    frozenset(("win", "d")),
    frozenset(("win", "x")),
    frozenset(("ctrl", "alt", "delete")),
    frozenset(("ctrl", "shift", "esc")),
}
_KEY_ALIASES = {
    "control": "ctrl", "return": "enter", "escape": "esc",
    "del": "delete", "windows": "win", "meta": "win", "cmd": "win",
    "pgup": "pageup", "pgdn": "pagedown",
}


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("mi", _MOUSEINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _key_input(vk: int, scan: int, flags: int) -> _INPUT:
    inp = _INPUT()
    inp.type = _INPUT_KEYBOARD
    inp.u.ki.wVk = vk
    inp.u.ki.wScan = scan
    inp.u.ki.dwFlags = flags
    return inp


def _send_inputs(inputs: list[_INPUT]) -> None:
    """One SendInput batch — kept small so tests can fake the hardware."""
    if not inputs:
        return
    user32 = ctypes.windll.user32
    array = (_INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(inputs), array, ctypes.sizeof(_INPUT))
    if sent != len(inputs):
        raise OSError(f"SendInput accepted {sent} of {len(inputs)} events")


def _send_key(vk: int) -> None:
    _send_inputs([_key_input(vk, 0, 0), _key_input(vk, 0, _KEYEVENTF_KEYUP)])
    time.sleep(0.03)


def _send_hotkey(keys: list[str]) -> None:
    """Press a key combination, e.g. ``["ctrl", "l"]`` for the address bar.

    Modifiers are held down in order and released in reverse, which is what
    apps expect (Ctrl down -> L -> L up -> Ctrl up).
    """
    vks: list[int] = []
    for key in keys:
        name = str(key or "").strip().lower()
        vk = _VK.get(name)
        if vk is None and len(name) == 1:
            vk = ord(name.upper())
        if vk is None:
            raise ValueError(f"Unknown key: {key}")
        vks.append(vk)
    if not vks:
        return
    events = [_key_input(vk, 0, 0) for vk in vks]
    events += [_key_input(vk, 0, _KEYEVENTF_KEYUP) for vk in reversed(vks)]
    _send_inputs(events)
    time.sleep(0.03)


# --------------------------------------------------------------- mouse input

_MOUSE_BUTTONS = {
    "left": (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
    "right": (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
    "middle": (_MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP),
}


def _mouse_input(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
    inp = _INPUT()
    inp.type = _INPUT_MOUSE
    inp.u.mi.dx = dx
    inp.u.mi.dy = dy
    inp.u.mi.mouseData = data
    inp.u.mi.dwFlags = flags
    return inp


def _virtual_screen() -> tuple[int, int, int, int]:
    """(left, top, width, height) in physical pixels, multi-monitor aware."""
    user32 = ctypes.windll.user32
    left = user32.GetSystemMetrics(76)   # SM_XVIRTUALSCREEN
    top = user32.GetSystemMetrics(77)    # SM_YVIRTUALSCREEN
    width = user32.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
    height = user32.GetSystemMetrics(79) # SM_CYVIRTUALSCREEN
    if width <= 0 or height <= 0:
        width = user32.GetSystemMetrics(0)
        height = user32.GetSystemMetrics(1)
    return left, top, width, height


def _send_click(x: int, y: int, button: str = "left", clicks: int = 1) -> None:
    """Move the pointer and click at screen pixels using one SendInput batch."""
    left, top, width, height = _virtual_screen()
    if width <= 0 or height <= 0:
        raise OSError("Could not read the screen size")
    if not (left <= x < left + width and top <= y < top + height):
        raise ValueError(f"({x}, {y}) is outside the screen")
    name = str(button or "left").lower()
    if name not in _MOUSE_BUTTONS:
        raise ValueError(f"Unknown mouse button: {button}")
    clicks = max(1, min(int(clicks or 1), 3))
    ax = int(round((x - left) * 65535 / max(width - 1, 1)))
    ay = int(round((y - top) * 65535 / max(height - 1, 1)))
    _send_inputs([_mouse_input(
        _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
        ax, ay,
    )])
    time.sleep(0.08)
    down, up = _MOUSE_BUTTONS[name]
    events: list[_INPUT] = []
    for _ in range(clicks):
        events.extend((_mouse_input(down), _mouse_input(up)))
    _send_inputs(events)
    time.sleep(0.05)


def _utf16_units(text: str) -> list[int]:
    """UTF-16 code units — surrogate pairs included, so emoji work too."""
    encoded = text.encode("utf-16-le")
    return [int.from_bytes(encoded[i:i + 2], "little")
            for i in range(0, len(encoded), 2)]


def _send_unicode_text(text: str) -> None:
    """Type arbitrary Unicode via KEYEVENTF_UNICODE (works in any app)."""
    events: list[_INPUT] = []
    for char in text:
        if char == "\n":
            events.append(_key_input(_VK["enter"], 0, 0))
            events.append(_key_input(_VK["enter"], 0, _KEYEVENTF_KEYUP))
        elif char == "\t":
            events.append(_key_input(_VK["tab"], 0, 0))
            events.append(_key_input(_VK["tab"], 0, _KEYEVENTF_KEYUP))
        else:
            for unit in _utf16_units(char):
                events.append(_key_input(0, unit, _KEYEVENTF_UNICODE))
                events.append(_key_input(0, unit, _KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP))
    _send_inputs(events)


def _clean_text(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _type_text(text: str, _ctx: ToolContext = None) -> dict:
    text = _clean_text(text)
    if len(text) > _MAX_TEXT:
        return {"success": False,
                "output": f"That's too long to type (max {_MAX_TEXT} characters)."}
    try:
        _send_unicode_text(text)
        return {"success": True, "output": "Typed."}
    except Exception as exc:
        return {"success": False, "output": f"Could not type: {exc}"}


def _type_into_window(
    text: str,
    window: str = "",
    press_enter: bool = False,
    _ctx: ToolContext = None,
) -> dict:
    """Type (or search) inside a named open application.

    Focuses the window first when one is given, so "type hello in notepad" and
    "search for cats in chrome" land in the right place instead of whatever
    happened to have focus.
    """
    text = _clean_text(text)
    if len(text) > _MAX_TEXT:
        return {"success": False,
                "output": f"That's too long to type (max {_MAX_TEXT} characters)."}
    target = str(window or "").strip()
    if not text and not press_enter:
        return {"success": False, "output": "What should I type?"}
    if target:
        from tools.windows import _focus_window

        focused = _focus_window(target, _ctx)
        if not focused.get("success"):
            return {"success": False,
                    "output": focused.get("output")
                    or f"I couldn't find a window called '{target}'."}
        time.sleep(0.2)  # give the target window time to take keyboard focus
    try:
        if text:
            _send_unicode_text(text)
        if press_enter:
            _send_key(_VK["enter"])
    except Exception as exc:
        return {"success": False, "output": f"Could not type: {exc}"}
    where = f" into {target}" if target else ""
    output = f"Typed{where}"
    if press_enter:
        output += " and pressed Enter"
    return {
        "success": True,
        "output": output + ".",
        "data": {"window": target, "pressed_enter": bool(press_enter)},
    }


def _press_key(key: str, _ctx: ToolContext = None) -> dict:
    vk = _VK.get(key.lower())
    if vk is None and len(key) == 1:
        vk = ord(key.upper())
    if vk is None:
        return {"success": False, "output": f"Unknown key: {key}"}
    try:
        _send_key(vk)
        return {"success": True, "output": f"Pressed {key}."}
    except Exception as exc:
        return {"success": False, "output": f"Could not press key: {exc}"}


def _parse_combo(keys: str) -> list[str]:
    parts = [p.strip().lower() for p in re.split(r"\s*\+\s*", str(keys or ""))
             if p.strip()]
    return [_KEY_ALIASES.get(p, p) for p in parts]


def _press_keys(keys: str, window: str = "", _ctx: ToolContext = None) -> dict:
    """Press a keyboard shortcut such as ``ctrl+l`` or ``alt+tab``."""
    parts = _parse_combo(keys)
    if not parts:
        return {"success": False, "output": "Which keys should I press?"}
    if len(parts) > 4:
        return {"success": False, "output": "That's too many keys at once."}
    if frozenset(parts) in _BLOCKED_COMBOS:
        return {"success": False,
                "output": f"I won't press {'+'.join(parts)} — use the dedicated "
                          f"tool for closing apps or locking the screen."}
    for part in parts:
        if _VK.get(part) is None and len(part) != 1:
            return {"success": False, "output": f"Unknown key: {part}"}
    target = str(window or "").strip()
    if target:
        from tools.windows import _focus_window

        focused = _focus_window(target, _ctx)
        if not focused.get("success"):
            return {"success": False,
                    "output": focused.get("output")
                    or f"I couldn't find a window called '{target}'."}
        time.sleep(0.2)
    try:
        _send_hotkey(parts)
    except Exception as exc:
        return {"success": False, "output": f"Could not press {keys}: {exc}"}
    combo = "+".join(parts)
    where = f" in {target}" if target else ""
    return {"success": True, "output": f"Pressed {combo}{where}.",
            "data": {"keys": parts, "window": target}}


# ---------------------------------------------------------------- time/info


def _get_current_time(_ctx: ToolContext = None) -> dict:
    now = dt.datetime.now()
    return {
        "success": True,
        "output": now.strftime("%I:%M %p").lstrip("0"),
        "data": {"time": now.isoformat()},
    }


def _get_current_date(_ctx: ToolContext = None) -> dict:
    now = dt.date.today()
    return {"success": True, "output": now.strftime("%A, %B %d, %Y"), "data": {"date": now.isoformat()}}


def _get_system_info(_ctx: ToolContext = None) -> dict:
    try:
        from utils.system import detect_hardware

        hw = detect_hardware()
        info = {
            "os": hw.os_name,
            "cpu": hw.cpu_name,
            "cpu_threads": hw.cpu_threads,
            "ram_gb": round(hw.ram_total_gb, 1),
            "gpu": hw.gpu,
        }
        return {"success": True, "output": json.dumps(info), "data": info}
    except Exception as exc:
        return {"success": False, "output": f"Could not read system info: {exc}"}


# ------------------------------------------------------------------ memory


def _save_memory(content: str, _ctx: ToolContext = None) -> dict:
    ctx: ToolContext = _ctx
    if ctx.memory is None:
        return {"success": False, "output": "Memory system unavailable"}
    memory_id = ctx.memory.save_memory(content, kind="memory")
    return {"success": True, "output": "I'll remember that.", "data": {"memory_id": memory_id}}


def _search_memory(query: str, _ctx: ToolContext = None) -> dict:
    ctx: ToolContext = _ctx
    if ctx.memory is None:
        return {"success": False, "output": "Memory system unavailable"}
    rows = ctx.memory.search_memory(query, limit=10)
    if not rows:
        return {"success": True, "output": "No matching memories.", "data": {"memories": []}}
    previews = [{"id": r["id"], "text": r["content"][:200]} for r in rows]
    return {"success": True, "output": f"Found {len(rows)} memory item(s).", "data": {"memories": previews}}


def _rename_assistant(name: str, _ctx: ToolContext = None) -> dict:
    """Change what the assistant is called: "call yourself Max".

    The wake phrase is "Hey <name>" and is derived from this value, so the
    host is notified to re-arm the wake-word listener rather than storing a
    phrase here.
    """
    ctx: ToolContext = _ctx
    cleaned = " ".join(str(name or "").split()).strip(" .,!?:;\"'")
    if not cleaned:
        return {"success": False, "output": "What should I be called?"}
    if len(cleaned) > 40:
        return {"success": False, "output": "That name is too long — try something shorter."}
    settings = ctx.settings
    if settings is None:
        return {"success": False, "output": "Settings are unavailable right now."}
    settings.set("general.agent_name", cleaned)
    settings.save()
    ctx.on_agent_renamed()
    phrase = settings.wake_phrase
    return {
        "success": True,
        "output": f"I'm {cleaned} now. Say \"{phrase}\" to wake me.",
        "data": {"name": cleaned, "wake_phrase": phrase},
    }


def build_tools() -> list:
    return [
        Tool(name="get_current_time", description="Return the current local time.",
             parameters={"type": "object", "properties": {}}, handler=_get_current_time),
        Tool(name="get_current_date", description="Return today's date.",
             parameters={"type": "object", "properties": {}}, handler=_get_current_date),
        Tool(name="get_system_info", description="Return OS, CPU, and RAM information.",
             parameters={"type": "object", "properties": {}}, handler=_get_system_info),
        Tool(name="rename_assistant",
             description=(
                 "Change the assistant's own name, e.g. when the user says "
                 "'your name is Max' or 'call yourself Jarvis'. The wake phrase "
                 "becomes 'Hey <name>' automatically."
             ),
             parameters={
                 "type": "object",
                 "properties": {
                     "name": {"type": "string",
                              "description": "The new assistant name, e.g. Max"},
                 },
                 "required": ["name"],
             },
             handler=_rename_assistant),
        Tool(name="type_text",
             description=("Type text (any Unicode, including emoji) into the "
                          "focused window."),
             parameters={"type": "object", "properties": {"text": {"type": "string"}},
                         "required": ["text"]}, handler=_type_text),
        Tool(name="type_into_window",
             description=(
                 "Type or search inside an open application. Use this for "
                 "'type hello in notepad' or 'search for cats in chrome': it "
                 "focuses the named window first, types the text, and can press "
                 "Enter to submit a search. Omit 'window' to type into whatever "
                 "is focused."
             ),
             parameters={
                 "type": "object",
                 "properties": {
                     "text": {"type": "string", "description": "The text to type"},
                     "window": {"type": "string",
                                "description": "App or window-title fragment; empty = focused window"},
                     "press_enter": {"type": "boolean",
                                     "description": "Press Enter after typing (e.g. to submit a search)"},
                 },
                 "required": ["text"],
             },
             handler=_type_into_window),
        Tool(name="press_key",
             description="Press a single key (e.g. enter, tab, space, esc, up, down).",
             parameters={"type": "object", "properties": {"key": {"type": "string"}},
                         "required": ["key"]}, handler=_press_key),
        Tool(name="press_keys",
             description=(
                 "Press a keyboard shortcut or key combination, e.g. 'ctrl+l', "
                 "'ctrl+shift+p', 'alt+tab', 'enter'. Focuses 'window' first when "
                 "given. Use type_text/type_into_window for typing and press_key "
                 "for a single key. Window-closing/locking combos are refused."
             ),
             parameters={
                 "type": "object",
                 "properties": {
                     "keys": {"type": "string",
                              "description": "Combination joined with '+', e.g. ctrl+l"},
                     "window": {"type": "string",
                                "description": "App or window-title fragment to focus first"},
                 },
                 "required": ["keys"],
             },
             handler=_press_keys),
        Tool(name="save_memory",
             description="Save a useful fact the user asked to remember.",
             parameters={"type": "object", "properties": {"content": {"type": "string"}},
                         "required": ["content"]}, handler=_save_memory),
        Tool(name="search_memory",
             description="Search previously saved memories.",
             parameters={"type": "object", "properties": {"query": {"type": "string"}},
                         "required": ["query"]}, handler=_search_memory),
    ]
