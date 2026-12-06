"""Windows automation tools.

Uses pywin32 / SendInput — never arbitrary shell commands for these
operations. All pywin32 imports are lazy so the module imports cleanly in
tests without the dependency installed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from tools.permissions import PermissionLevel
from tools.registry import ToolContext, Tool

# Friendly-name -> launch target. Only well-known, stable Windows entries.
_ALIASES = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "paint": "mspaint.exe",
    "explorer": "explorer.exe",
    "file explorer": "explorer.exe",
    "command prompt": "cmd.exe",
    "cmd": "cmd.exe",
    "powershell": "powershell.exe",
    "task manager": "taskmgr.exe",
    "settings": "ms-settings:",
    "control panel": "control.exe",
    "this pc": "explorer.exe",
    "vs code": "code.exe",
    "vscode": "code.exe",
    "visual studio code": "code.exe",
    "windows terminal": "wt.exe",
    "terminal": "wt.exe",
    "notepad++": "notepad++.exe",
}

# Apps whose exe lives outside PATH even though the alias is well known.
_KNOWN_INSTALLS = {
    "code.exe": (r"Programs\Microsoft VS Code\Code.exe",),
    "spotify.exe": (r"Spotify\Spotify.exe",),
}

# Shortcuts Windows installs its own Start Menu shortcuts into.
_START_MENU_DIRS = (
    r"Microsoft\Windows\Start Menu\Programs",
)

_COMMON_DIRS = [
    Path(os.environ.get("ProgramFiles", "C:/Program Files")),
    Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")),
    Path(os.environ.get("LOCALAPPDATA", "")),
]


def _start_menu_dirs() -> list[Path]:
    roots = []
    for env in ("APPDATA", "PROGRAMDATA"):
        base = os.environ.get(env)
        if base:
            roots.append(Path(base).joinpath(_START_MENU_DIRS[0]))
    return roots


def _shortcut_stem_key(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _find_start_menu_app(name: str) -> str | None:
    """Find an installed app through its Start Menu shortcut.

    Covers Chrome, WhatsApp, Spotify, VS Code and friends, which have no PATH
    entry and no App Paths registration.
    """
    wanted = _shortcut_stem_key(name)
    if not wanted:
        return None
    partial = None
    for base in _start_menu_dirs():
        if not base.is_dir():
            continue
        for shortcut in base.rglob("*.lnk"):
            stem = _shortcut_stem_key(shortcut.stem)
            if "uninstall" in stem:
                continue
            if stem == wanted:
                return str(shortcut)
            if partial is None and (wanted in stem or stem in wanted):
                partial = str(shortcut)
    return partial


def _resolve_target(name: str) -> str | None:
    """Resolve a friendly name / exe / path to something we can launch."""
    name = name.strip()
    if not name:
        return None
    lowered = name.lower()
    if lowered in _ALIASES:
        alias = _ALIASES[lowered]
        if alias.startswith("ms-settings:"):
            return alias
        found = shutil.which(alias)
        if found:
            return found
        for relative in _KNOWN_INSTALLS.get(alias.lower(), ()):
            for base in _COMMON_DIRS:
                candidate = base / relative if base else None
                if candidate is not None and candidate.is_file():
                    return str(candidate)
        shortcut = _find_start_menu_app(name)
        return shortcut or alias
    if "\\" in name or "/" in name:
        path = Path(name)
        return str(path) if path.exists() else None
    if name.lower().endswith(".exe"):
        found = shutil.which(name)
        if found:
            return found
        for base in _COMMON_DIRS:
            if not base:
                continue
            for candidate in base.rglob(name):
                return str(candidate)
        return None
    # Try a bare executable name on PATH.
    found = shutil.which(name) or shutil.which(f"{name}.exe")
    if found:
        return found
    # Installed apps hiding behind a Start Menu shortcut (Chrome, Spotify…).
    return _find_start_menu_app(name)


def _open_application(name: str, _ctx: ToolContext) -> dict:
    target = _resolve_target(name)
    if not target:
        return {"success": False, "output": f"I couldn't find '{name}' installed on this PC."}
    try:
        if target.startswith("ms-settings:"):
            subprocess.Popen(["explorer.exe", target])  # noqa: S603 - fixed prefix
        elif target.lower().endswith(".lnk"):
            os.startfile(target)  # type: ignore[attr-defined]  # Windows only
        else:
            subprocess.Popen([target], shell=False)  # noqa: S603 - no shell, safe path
        return {"success": True, "output": f"Opened {name}.", "data": {"target": target}}
    except OSError as exc:
        return {"success": False, "output": f"Failed to open {name}: {exc}"}


def _close_application(name: str, _ctx: ToolContext) -> dict:
    import win32api  # type: ignore
    import win32con  # type: ignore
    import win32gui  # type: ignore
    import win32process  # type: ignore

    wanted = name.lower().replace(".exe", "")
    closed = []

    def _enum(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            handle = win32api.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            exe = win32process.GetModuleFileNameEx(handle) if handle else ""
            win32api.CloseHandle(handle) if handle else None
            base = os.path.basename(exe).lower().replace(".exe", "")
            if base == wanted:
                win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
                closed.append(win32gui.GetWindowText(hwnd))
        except Exception:
            pass

    try:
        win32gui.EnumWindows(_enum, None)
    except Exception as exc:
        return {"success": False, "output": f"Failed to enumerate windows: {exc}"}
    if closed:
        return {"success": True, "output": f"Closed {len(closed)} window(s)"}
    return {"success": False, "output": f"No open window found for '{name}'"}


def _window_matches(name: str, title: str, exe: str) -> bool:
    """Pure match test: a friendly name, exe name, or window-title fragment."""
    wanted = (name or "").strip().lower().replace(".exe", "")
    if not wanted:
        return False
    title_l = (title or "").lower()
    exe_l = os.path.basename(exe or "").lower().replace(".exe", "")
    return wanted == exe_l or wanted in title_l or wanted in exe_l


# Windows' own helper windows that would otherwise look like user apps.
_SHELL_WINDOW_TITLES = {"Program Manager", "Microsoft Text Input Application",
                       "Windows Input Experience"}
_SHELL_EXES = {"textinputhost.exe"}


def _open_windows() -> list[dict]:
    """Every visible, titled top-level window (hwnd, title, exe path)."""
    import win32api  # type: ignore
    import win32gui  # type: ignore
    import win32process  # type: ignore

    rows: list[dict] = []

    def _collect(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return
        title = win32gui.GetWindowText(hwnd) or ""
        if not title or title in _SHELL_WINDOW_TITLES:
            return
        exe = ""
        try:
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            handle = win32api.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if handle:
                exe = win32process.GetModuleFileNameEx(handle, 0)
                win32api.CloseHandle(handle)
        except Exception:
            pass
        if os.path.basename(exe or "").lower() in _SHELL_EXES:
            return
        rows.append({"hwnd": hwnd, "title": title, "exe": exe})

    win32gui.EnumWindows(_collect, None)
    return rows


def _focus_window(name: str, _ctx: ToolContext) -> dict:
    """Bring an already-open window to the front by app name or title."""
    import win32con  # type: ignore
    import win32gui  # type: ignore

    try:
        rows = _open_windows()
    except Exception as exc:
        return {"success": False, "output": f"Failed to enumerate windows: {exc}"}
    for row in rows:
        if not _window_matches(name, row["title"], row["exe"]):
            continue
        try:
            hwnd = row["hwnd"]
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
        except Exception as exc:
            return {"success": False, "output": f"Could not focus '{name}': {exc}"}
        return {"success": True, "output": f"Switched to {row['title']}",
                "data": {"title": row["title"]}}
    return {"success": False, "output": f"No open window found for '{name}'"}


def _app_name(exe: str, title: str = "") -> str:
    """Human-friendly application name for a window row."""
    base = os.path.basename(exe or "").lower().replace(".exe", "")
    known = {
        "chrome": "Chrome", "msedge": "Edge", "firefox": "Firefox",
        "brave": "Brave", "code": "Visual Studio Code", "explorer": "File Explorer",
        "notepad": "Notepad", "winword": "Word", "excel": "Excel",
        "powerpnt": "PowerPoint", "vlc": "VLC", "spotify": "Spotify",
        "discord": "Discord", "whatsapp": "WhatsApp", "telegram": "Telegram",
        "slack": "Slack", "teams": "Teams", "cmd": "Command Prompt",
        "windowsterminal": "Windows Terminal", "wt": "Windows Terminal",
        "powershell": "PowerShell", "chrome_proxy": "Chrome",
    }
    if base in known:
        return known[base]
    if base:
        return base.replace("_", " ").title()
    # No exe path (e.g. a store app): fall back to the title's tail.
    tail = (title or "").split(" - ")[-1].strip()
    return tail or "Unknown app"


def _summarize_apps(rows: list[dict]) -> list[dict]:
    """Group window rows by application, keeping the first title seen."""
    order: list[str] = []
    grouped: dict[str, dict] = {}
    for row in rows:
        name = _app_name(row.get("exe", ""), row.get("title", ""))
        if name not in grouped:
            grouped[name] = {"name": name, "titles": []}
            order.append(name)
        grouped[name]["titles"].append(row.get("title", ""))
    return [grouped[name] for name in order]


def _list_open_windows(_ctx: ToolContext) -> dict:
    try:
        rows = _open_windows()
    except Exception as exc:
        return {"success": False, "output": f"Could not list windows: {exc}"}
    if not rows:
        return {"success": True, "output": "No windows are open.",
                "data": {"windows": [], "apps": []}}
    apps = _summarize_apps(rows)
    titles = [row["title"] for row in rows]
    parts = []
    for app in apps[:12]:
        count = len(app["titles"])
        suffix = f" ({count} windows)" if count > 1 else ""
        parts.append(f"{app['name']}{suffix}")
    output = f"{len(apps)} application(s), {len(rows)} window(s): " + "; ".join(parts)
    return {
        "success": True,
        "output": output,
        "data": {"windows": titles[:25], "apps": apps[:25]},
    }


_ACTIONS = {
    "minimize": "minimized",
    "maximize": "maximized",
    "restore": "restored",
    "focus": "switched to",
}


def _window_action(action: str, name: str = "", _ctx: ToolContext = None) -> dict:
    """Minimise / maximise / restore / focus a window.

    With no name the foreground window is the target, so "minimize this" and
    "maximize it" work without the assistant having to ask which window.
    Closing goes through close_application so it keeps its confirmation.
    """
    import win32con  # type: ignore
    import win32gui  # type: ignore

    verb = _ACTIONS.get(str(action or "").strip().lower())
    if verb is None:
        return {"success": False,
                "output": f"Unknown window action '{action}'. Try: {', '.join(_ACTIONS)}."}
    wanted = str(name or "").strip()
    try:
        if wanted:
            match = None
            for row in _open_windows():
                if _window_matches(wanted, row["title"], row["exe"]):
                    match = row
                    break
            if match is None:
                return {"success": False,
                        "output": f"No open window found for '{wanted}'."}
            hwnd, title = match["hwnd"], match["title"]
        else:
            hwnd = win32gui.GetForegroundWindow()
            title = win32gui.GetWindowText(hwnd) or "the active window"
        if not hwnd:
            return {"success": False, "output": "There is no active window."}

        key = str(action).strip().lower()
        if key == "minimize":
            if win32gui.IsIconic(hwnd):
                return {"success": True, "output": f"{title} is already minimized.",
                        "data": {"title": title}}
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
        elif key == "maximize":
            win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
        elif key == "restore":
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        elif key == "focus":
            if win32gui.IsIconic(hwnd):
                win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return {"success": False, "output": f"Could not {action} the window: {exc}"}
    return {"success": True, "output": f"{verb.capitalize()} {title}.",
            "data": {"title": title, "action": key}}


def _get_active_window(_ctx: ToolContext) -> dict:
    import win32gui  # type: ignore

    try:
        hwnd = win32gui.GetForegroundWindow()
        title = win32gui.GetWindowText(hwnd) or "Unknown"
        return {
            "success": True,
            "output": f"Active window: {title}",
            "data": {"title": title},
        }
    except Exception as exc:
        return {"success": False, "output": f"Could not read active window: {exc}"}


def build_tools() -> list:
    return [
        Tool(
            name="open_application",
            description=(
                "Open or launch an application on Windows. Accepts a friendly "
                "name ('notepad', 'chrome', 'whatsapp', 'vs code', 'spotify'), "
                "an .exe name, or a full path. Use open_website for websites."
            ),
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Application name or path"}},
                "required": ["name"],
            },
            handler=_open_application,
        ),
        Tool(
            name="launch_application",
            description="Alias for open_application: launch an application.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=_open_application,
        ),
        Tool(
            name="close_application",
            description="Close an application by name (e.g. 'notepad'). Sends a close request to its windows.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=_close_application,
            # Losing unsaved work is easy to do by accident, so ask first.
            permission=PermissionLevel.CONFIRM,
        ),
        Tool(
            name="get_active_window",
            description="Return the title of the currently active window.",
            parameters={"type": "object", "properties": {}},
            handler=_get_active_window,
        ),
        Tool(
            name="focus_window",
            description=(
                "Switch to an already-open window by application name or a "
                "fragment of its title (e.g. 'chrome', 'code', 'spotify'). "
                "Restores it first if it is minimised."
            ),
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            handler=_focus_window,
        ),
        Tool(
            name="list_open_windows",
            description=(
                "List which applications and windows are currently open, grouped "
                "by application with their window titles."
            ),
            parameters={"type": "object", "properties": {}},
            handler=_list_open_windows,
        ),
        Tool(
            name="window_action",
            description=(
                "Minimize, maximize, restore or focus a window, or switch to it. "
                "Omit 'name' to act on the window the user is currently looking "
                "at (for 'minimize this'); give 'name' as an app or title "
                "fragment (e.g. 'chrome', 'notepad'). Use close_application to "
                "close one."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["minimize", "maximize", "restore", "focus"],
                        "description": "What to do with the window",
                    },
                    "name": {"type": "string",
                             "description": "App or title fragment; empty = active window"},
                },
                "required": ["action"],
            },
            handler=_window_action,
        ),
    ]
