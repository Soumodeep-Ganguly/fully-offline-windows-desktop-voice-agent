"""Per-app keyboard recipes for apps that do not expose their UI tree.

WhatsApp Desktop renders inside a WebView2 pane whose chat content is not
visible to Windows UI Automation, and VS Code's editor is a canvas. For those,
the reliable approach is the same keyboard choreography a person would use:
focus the window, use its search/shortcut keys, type with ``SendInput``.

Both tools are bounded (short sleeps, no polling loops beyond startup) and the
WhatsApp send is confirmed by ``ToolRegistry`` before it runs.
"""

from __future__ import annotations

import subprocess
import time

from tools.permissions import PermissionLevel
from tools.registry import Tool, ToolContext
from tools.system import _MAX_TEXT, _clean_text, _send_click

_WHATSAPP_MAX = 2000


def _find_app_window(*fragments: str) -> dict | None:
    from tools.windows import _open_windows

    wanted = [f.lower() for f in fragments if f]
    try:
        rows = _open_windows()
    except Exception:  # noqa: BLE001 - window enumeration boundary
        return None
    for row in rows:
        text = f"{row.get('title', '')} {row.get('exe', '')}".lower()
        if any(fragment in text for fragment in wanted):
            return row
    return None


def _focus_app(fragment: str, _ctx: ToolContext) -> tuple[bool, str]:
    from tools.windows import _focus_window

    result = _focus_window(fragment, _ctx)
    return bool(result.get("success")), str(result.get("output") or "")


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    import win32gui  # type: ignore

    return tuple(win32gui.GetWindowRect(hwnd))  # type: ignore[return-value]


def _composer_point(rect: tuple[int, int, int, int]) -> tuple[int, int]:
    """The WhatsApp message box sits near the bottom-centre of the window."""
    left, top, right, bottom = rect
    width = max(right - left, 0)
    height = max(bottom - top, 0)
    x = left + width // 2
    y = bottom - max(48, int(height * 0.06))
    return x, y


def _send_whatsapp_message(contact: str, message: str, dry_run: bool = False,
                           _ctx: ToolContext = None) -> dict:
    contact = " ".join(str(contact or "").split())
    message = " ".join(str(message or "").splitlines()).strip()
    if not contact:
        return {"success": False, "output": "Who should I message on WhatsApp?"}
    if not message and not dry_run:
        return {"success": False, "output": "What should I say?"}
    if len(message) > _WHATSAPP_MAX:
        return {"success": False,
                "output": f"That message is too long (max {_WHATSAPP_MAX} characters)."}

    row = _find_app_window("whatsapp")
    if row is None:
        return {"success": False,
                "output": "WhatsApp isn't open. Open WhatsApp Desktop first, "
                          "then ask me again."}
    ok, output = _focus_app("whatsapp", _ctx)
    if not ok:
        return {"success": False,
                "output": output or "I couldn't focus WhatsApp."}
    row = _find_app_window("whatsapp") or row

    from tools.system import _VK, _send_hotkey, _send_key, _send_unicode_text

    try:
        time.sleep(0.35)
        # Ctrl+F is WhatsApp's chat search; open the top result for the contact.
        _send_hotkey(["ctrl", "f"])
        time.sleep(0.35)
        _send_hotkey(["ctrl", "a"])
        _send_unicode_text(contact)
        time.sleep(0.9)
        _send_key(_VK["enter"])
        time.sleep(0.9)
        _send_key(_VK["esc"])
        time.sleep(0.25)
        if dry_run:
            return {
                "success": True,
                "output": f"Opened the WhatsApp chat with {contact} "
                          f"(dry run - nothing was sent).",
                "data": {"contact": contact, "dry_run": True},
            }
        rect = _window_rect(row["hwnd"])
        if rect[2] <= rect[0] or rect[3] <= rect[1]:
            return {"success": False,
                    "output": "I couldn't read the WhatsApp window position, so "
                              "I didn't send anything."}
        x, y = _composer_point(rect)
        _send_click(x, y)
        time.sleep(0.3)
        _send_unicode_text(message)
        time.sleep(0.2)
        _send_key(_VK["enter"])
        time.sleep(0.2)
    except Exception as exc:  # noqa: BLE001 - input boundary
        return {"success": False, "output": f"WhatsApp automation failed: {exc}"}
    return {
        "success": True,
        "output": f"Sent the message to {contact} on WhatsApp.",
        "data": {"contact": contact, "dry_run": False},
    }


def _ensure_vscode(file: str, _ctx: ToolContext) -> tuple[dict | None, str]:
    from tools.windows import _focus_window, _resolve_target

    row = _find_app_window("visual studio code", "code.exe")
    if row is not None:
        focused = _focus_window(row["title"], _ctx)
        if not focused.get("success"):
            return None, str(focused.get("output") or "I couldn't focus VS Code.")
        return row, ""
    target = _resolve_target("vscode")
    if not target:
        return None, "VS Code isn't installed (I couldn't find the 'code' command)."
    args = [target] + ([str(file)] if file else [])
    try:
        subprocess.Popen(args, shell=False)  # noqa: S603 - resolved install path
    except OSError as exc:
        return None, f"Could not start VS Code: {exc}"
    for _ in range(20):
        time.sleep(0.5)
        row = _find_app_window("visual studio code", "code.exe")
        if row is not None:
            _focus_window(row["title"], _ctx)
            return row, ""
    return None, "VS Code didn't open in time."


def _vscode_type(text: str, file: str = "", line: int | None = None,
                 save: bool = False, _ctx: ToolContext = None) -> dict:
    body = _clean_text(str(text or ""))
    if not body:
        return {"success": False, "output": "What should I type in VS Code?"}
    if len(body) > _MAX_TEXT:
        return {"success": False,
                "output": f"That's too long to type (max {_MAX_TEXT} characters)."}
    row, error = _ensure_vscode(str(file or "").strip(), _ctx)
    if row is None:
        return {"success": False, "output": error}

    from tools.system import _VK, _send_hotkey, _send_key, _send_unicode_text

    try:
        time.sleep(0.3)
        if file:
            # Ctrl+P quick-open works for files in the open workspace (and for
            # the file passed on the command line when VS Code was launched).
            _send_hotkey(["ctrl", "p"])
            time.sleep(0.25)
            _send_unicode_text(str(file))
            time.sleep(0.45)
            _send_key(_VK["enter"])
            time.sleep(0.6)
        if line is not None:
            _send_hotkey(["ctrl", "g"])
            time.sleep(0.2)
            _send_unicode_text(str(int(line)))
            time.sleep(0.1)
            _send_key(_VK["enter"])
            time.sleep(0.3)
        _send_unicode_text(body)
        if save:
            time.sleep(0.2)
            _send_hotkey(["ctrl", "s"])
    except Exception as exc:  # noqa: BLE001 - input boundary
        return {"success": False, "output": f"VS Code automation failed: {exc}"}

    where = f" in {file}" if file else ""
    if line is not None:
        where += f" at line {int(line)}"
    output = f"Typed in VS Code{where}"
    output += " and saved." if save else "."
    return {
        "success": True,
        "output": output,
        "data": {"file": str(file or ""), "line": line, "saved": bool(save)},
    }


def build_tools() -> list:
    return [
        Tool(
            name="send_whatsapp_message",
            description=(
                "Send a WhatsApp Desktop message to an existing chat by contact "
                "name. It focuses WhatsApp, searches for the contact, opens the "
                "top chat, types the message and presses Enter. Set dry_run to "
                "open the chat without sending anything. This is a confirmed "
                "action."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "contact": {"type": "string",
                                "description": "Exact contact/chat name"},
                    "message": {"type": "string",
                                "description": "Message text (newlines become spaces)"},
                    "dry_run": {"type": "boolean",
                                "description": "Open the chat but do not send (default false)"},
                },
                "required": ["contact"],
            },
            handler=_send_whatsapp_message,
            permission=PermissionLevel.CONFIRM,
        ),
        Tool(
            name="vscode_type",
            description=(
                "Type text into Visual Studio Code. Optionally open a file "
                "first with Ctrl+P (the name/path must be reachable from the "
                "open workspace), jump to a line with Ctrl+G, and save with "
                "Ctrl+S. Use this instead of type_into_window for VS Code."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to type"},
                    "file": {"type": "string",
                             "description": "Optional file to open with Ctrl+P before typing"},
                    "line": {"type": "integer",
                             "description": "Optional line number to jump to"},
                    "save": {"type": "boolean",
                             "description": "Press Ctrl+S after typing (default false)"},
                },
                "required": ["text"],
            },
            handler=_vscode_type,
        ),
    ]
