"""Windows UI Automation + raw mouse tools.

``ui_click``/``ui_read`` find controls by their visible name through Windows UI
Automation (``uiautomation``, lazily imported). That works for native Win32/WPF
controls and for Chrome/Edge web content, but not for every Electron/canvas UI
(VS Code's editor, WhatsApp's WebView) — those use the keyboard recipes in
``tools/apps.py`` instead.

``click_at`` is the pixel fallback: it moves the pointer and clicks physical
screen coordinates. Prefer ``ui_click`` when a control name is known.
"""

from __future__ import annotations

import threading
import time

from tools.permissions import PermissionLevel
from tools.registry import Tool, ToolContext
from tools.system import _send_click

_MAX_READ_CHARS = 2000

_CONTROL_TYPES = {
    "button": "ButtonControl",
    "link": "HyperlinkControl",
    "hyperlink": "HyperlinkControl",
    "edit": "EditControl",
    "textbox": "EditControl",
    "text": "TextControl",
    "checkbox": "CheckBoxControl",
    "radio": "RadioButtonControl",
    "combobox": "ComboBoxControl",
    "menuitem": "MenuItemControl",
    "tab": "TabItemControl",
    "listitem": "ListItemControl",
    "document": "DocumentControl",
}

_uia_state = threading.local()


def _load_uia():
    """Import and per-thread-initialise uiautomation; return (module, error)."""
    try:
        import uiautomation as auto
    except Exception:  # noqa: BLE001 - optional dependency
        return None, (
            "UI Automation needs the 'uiautomation' package. Install it with "
            "`pip install uiautomation`."
        )
    try:
        # Its default '@AutomationLog.txt' would land in the working directory.
        auto.Logger.SetLogFile("")
    except Exception:  # noqa: BLE001 - logging is best-effort
        pass
    if not getattr(_uia_state, "ready", False):
        try:
            auto.InitializeUIAutomationInCurrentThread()
        except Exception as exc:  # noqa: BLE001 - COM boundary
            return None, f"Could not start UI Automation: {exc}"
        _uia_state.ready = True
    return auto, ""


def _top_window(auto, window: str):
    target = str(window or "").strip()
    if target:
        from tools.windows import _open_windows, _window_matches

        try:
            row = next((r for r in _open_windows()
                        if _window_matches(target, r["title"], r["exe"])), None)
        except Exception as exc:  # noqa: BLE001 - window enumeration
            return None, f"Failed to enumerate windows: {exc}"
        if row is None:
            return None, f"No open window matches '{target}'."
        try:
            return auto.ControlFromHandle(row["hwnd"]), ""
        except Exception as exc:  # noqa: BLE001 - UIA boundary
            return None, f"Could not attach to '{row['title']}': {exc}"
    try:
        focused = auto.GetForegroundControl()
    except Exception as exc:  # noqa: BLE001 - UIA boundary
        return None, f"Could not read the focused window: {exc}"
    if focused is None:
        return None, "There is no focused window."
    try:
        return focused.GetTopLevelControl(), ""
    except Exception:  # noqa: BLE001 - some providers refuse parents
        return focused, ""


def _control_type(auto, value: str):
    name = _CONTROL_TYPES.get(str(value or "").strip().lower())
    return getattr(auto.ControlType, name) if name else None


def _exists(control, seconds: float) -> bool:
    try:
        return bool(control.Exists(seconds, 0.3))
    except Exception:  # noqa: BLE001 - UIA boundary
        return False


def _find_control(auto, win, name: str, control_type: str = ""):
    wanted = str(name or "").strip()
    if not wanted:
        return None
    properties: dict = {"searchFromControl": win, "searchDepth": 20,
                        "Name": wanted}
    ctype = _control_type(auto, control_type)
    if ctype is not None:
        properties["ControlType"] = ctype
    control = auto.Control(**properties)
    if _exists(control, 3.0):
        return control
    properties.pop("Name", None)
    properties["SubName"] = wanted
    control = auto.Control(**properties)
    return control if _exists(control, 1.5) else None


def _invoke_control(auto, control) -> tuple[bool, str]:
    try:
        pattern = control.GetPattern(auto.PatternId.InvokePattern)
        pattern.Invoke()
        return True, "invoked"
    except Exception:  # noqa: BLE001 - pattern not supported
        pass
    try:
        control.GetLegacyIAccessiblePattern().DoDefaultAction()
        return True, "default action"
    except Exception:  # noqa: BLE001 - pattern not supported
        pass
    try:
        control.SetFocus()
        time.sleep(0.1)
        control.Click(simulateMove=False)
        return True, "clicked"
    except Exception as exc:  # noqa: BLE001 - UIA boundary
        return False, str(exc)


def _control_info(auto, control) -> dict:
    info = {
        "name": "", "type": "", "automation_id": "",
        "enabled": None, "offscreen": None, "rect": "", "value": "",
    }
    for key, getter in (
        ("name", "Name"),
        ("type", "ControlTypeName"),
        ("automation_id", "AutomationId"),
        ("enabled", "IsEnabled"),
        ("offscreen", "IsOffscreen"),
    ):
        try:
            info[key] = getattr(control, getter)
        except Exception:  # noqa: BLE001 - provider quirks
            pass
    try:
        info["rect"] = str(control.BoundingRectangle)
    except Exception:  # noqa: BLE001 - provider quirks
        pass
    try:
        value = control.GetPattern(auto.PatternId.ValuePattern).Value
        info["value"] = str(value or "")
    except Exception:  # noqa: BLE001 - pattern not supported
        try:
            value = control.GetLegacyIAccessiblePattern().Value
            info["value"] = str(value or "")
        except Exception:  # noqa: BLE001 - no value at all
            pass
    return info


def _tree_lines(control, max_items: int = 25, max_depth: int = 3) -> list[str]:
    lines: list[str] = []

    def walk(node, depth: int) -> None:
        if len(lines) >= max_items or depth > max_depth:
            return
        try:
            name = (node.Name or "").replace("\n", " ").strip()[:70]
            ctype = node.ControlTypeName
        except Exception:  # noqa: BLE001 - provider quirks
            return
        lines.append("  " * depth + (f"{ctype}: {name}" if name else ctype))
        try:
            children = node.GetChildren()
        except Exception:  # noqa: BLE001 - provider quirks
            children = []
        for child in children[:40]:
            walk(child, depth + 1)
            if len(lines) >= max_items:
                break

    walk(control, 0)
    return lines


def _click_at(x: int, y: int, button: str = "left", clicks: int = 1,
              window: str = "", _ctx: ToolContext = None) -> dict:
    try:
        x = int(x)
        y = int(y)
        clicks = int(clicks)
    except (TypeError, ValueError):
        return {"success": False, "output": "The click coordinates must be whole numbers."}
    if not 1 <= clicks <= 3:
        return {"success": False, "output": "I can click once, twice, or three times."}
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
        _send_click(x, y, str(button or "left").lower(), clicks)
    except Exception as exc:  # noqa: BLE001 - input boundary
        return {"success": False, "output": f"Could not click: {exc}"}
    return {
        "success": True,
        "output": f"Clicked at {x}, {y}.",
        "data": {"x": x, "y": y, "button": str(button or "left").lower(),
                 "clicks": clicks},
    }


def _ui_click(name: str, window: str = "", control_type: str = "",
              _ctx: ToolContext = None) -> dict:
    auto, error = _load_uia()
    if auto is None:
        return {"success": False, "output": error}
    wanted = str(name or "").strip()
    if not wanted:
        return {"success": False, "output": "Which control should I click?"}
    target = str(window or "").strip()
    if target:
        from tools.windows import _focus_window

        focused = _focus_window(target, _ctx)
        if not focused.get("success"):
            return {"success": False,
                    "output": focused.get("output")
                    or f"I couldn't find a window called '{target}'."}
        time.sleep(0.25)
    win, error = _top_window(auto, target)
    if win is None:
        return {"success": False, "output": error}
    control = _find_control(auto, win, wanted, control_type)
    if control is None:
        where = f" in {target}" if target else ""
        return {"success": False,
                "output": f"I couldn't find a control named '{wanted}'{where}."}
    ok, how = _invoke_control(auto, control)
    if not ok:
        return {"success": False,
                "output": f"I found '{wanted}' but couldn't activate it: {how}"}
    try:
        info = _control_info(auto, control)
    except Exception:  # noqa: BLE001 - element can disappear after invoke
        info = {"name": wanted, "type": str(control_type or "")}
    return {
        "success": True,
        "output": f"Clicked {info.get('type') or 'control'} '{info.get('name') or wanted}'.",
        "data": {"name": info.get("name") or wanted,
                 "type": info.get("type") or "", "via": how},
    }


def _ui_read(name: str = "", window: str = "", control_type: str = "",
             max_items: int = 25, _ctx: ToolContext = None) -> dict:
    auto, error = _load_uia()
    if auto is None:
        return {"success": False, "output": error}
    target = str(window or "").strip()
    win, error = _top_window(auto, target)
    if win is None:
        return {"success": False, "output": error}
    wanted = str(name or "").strip()
    if wanted:
        control = _find_control(auto, win, wanted, control_type)
        if control is None:
            where = f" in {target}" if target else ""
            return {"success": False,
                    "output": f"I couldn't find a control named '{wanted}'{where}."}
        info = _control_info(auto, control)
        label = info.get("name") or wanted
        ctype = info.get("type") or "control"
        if info.get("value"):
            output = f"{ctype} '{label}': {info['value']}"
        else:
            output = f"{ctype} '{label}'"
        return {"success": True, "output": output, "data": info}
    try:
        limit = max(1, min(int(max_items), 50))
    except (TypeError, ValueError):
        limit = 25
    lines = _tree_lines(win, max_items=limit)
    if not lines:
        return {"success": False,
                "output": "No readable controls were found in that window."}
    text = "\n".join(lines)
    if len(text) > _MAX_READ_CHARS:
        text = text[:_MAX_READ_CHARS - 3] + "..."
    return {"success": True, "output": text,
            "data": {"window": target or "foreground", "items": len(lines)}}


def build_tools() -> list:
    return [
        Tool(
            name="click_at",
            description=(
                "Click the mouse at physical screen coordinates (x, y). Use "
                "ui_click instead when the button/control name is known. "
                "Optionally focus a window first. This is a confirmed action."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "Screen x in pixels"},
                    "y": {"type": "integer", "description": "Screen y in pixels"},
                    "button": {"type": "string", "description": "left (default), right, or middle"},
                    "clicks": {"type": "integer", "description": "1-3 clicks, default 1"},
                    "window": {"type": "string", "description": "Window to focus first"},
                },
                "required": ["x", "y"],
            },
            handler=_click_at,
            permission=PermissionLevel.CONFIRM,
        ),
        Tool(
            name="ui_click",
            description=(
                "Click a button, link, menu item, checkbox or other control by "
                "its visible name using Windows UI Automation. Works in native "
                "apps and in Chrome/Edge pages; not in canvas/Electron editors "
                "like the VS Code text area. Optionally limit the search to one "
                "window and/or a control type (button, link, edit...)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string",
                             "description": "Visible/accessible name, e.g. 'Sign in'"},
                    "window": {"type": "string",
                               "description": "App or window-title fragment; empty = foreground"},
                    "control_type": {"type": "string",
                                     "description": "Optional: button, link, edit, text, checkbox, menuitem, tab..."},
                },
                "required": ["name"],
            },
            handler=_ui_click,
            permission=PermissionLevel.CONFIRM,
        ),
        Tool(
            name="ui_read",
            description=(
                "Read a named control's name, type and value via Windows UI "
                "Automation, or list the controls in a window when no name is "
                "given. Use it to see what is on screen before clicking."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string",
                             "description": "Control name (e.g. 'Address and search bar'); empty = list controls"},
                    "window": {"type": "string",
                               "description": "App or window-title fragment; empty = foreground"},
                    "control_type": {"type": "string",
                                     "description": "Optional control type filter"},
                    "max_items": {"type": "integer",
                                  "description": "Max controls to list (default 25, max 50)"},
                },
                "required": [],
            },
            handler=_ui_read,
        ),
    ]
