"""Desktop helper tools — folders, file search, battery, workstation lock.

Everything here is local and dependency-free: `ctypes` for the two Windows
system calls, `os` for the filesystem. The Python side never runs a shell, and
the file search is bounded (depth + entries examined + result limit) so a
command like "find every .pdf" cannot hang the assistant.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from tools.permissions import PermissionLevel
from tools.registry import ToolContext, Tool

DEFAULT_LIMIT = 25
MAX_LIMIT = 100
MAX_DEPTH = 5
MAX_ENTRIES = 20_000

_SKIP_DIRS = {
    "$recycle.bin", "appdata", "node_modules", "windows", "program files",
    "program files (x86)", "programdata", "system volume information",
    ".git", "__pycache__", ".venv", "venv",
}


def _is_windows() -> bool:
    from utils.platform import is_windows

    return is_windows()


def _expand(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path))).resolve()


def _open_folder(path: str = "", _ctx: ToolContext = None) -> dict:
    if not _is_windows():
        return {"success": False, "output": "Opening folders is Windows only."}
    target = _expand(path) if str(path).strip() else Path.home()
    if not target.exists():
        return {"success": False, "output": f"No such folder: {target}"}
    if not target.is_dir():
        return {"success": False, "output": f"Not a folder: {target}"}
    try:
        os.startfile(str(target))  # type: ignore[attr-defined]  # Windows only
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return {"success": False, "output": f"Could not open the folder: {exc}"}
    return {
        "success": True,
        "output": f"Opened {target.name or target}.",
        "data": {"path": str(target)},
    }


def _search_files(
    query: str,
    folder: str = "",
    extension: str = "",
    limit: int = DEFAULT_LIMIT,
    _ctx: ToolContext = None,
) -> dict:
    needle = str(query or "").strip().lower()
    if not needle:
        return {"success": False, "output": "What should I look for?"}
    root = _expand(folder) if str(folder).strip() else Path.home()
    if not root.is_dir():
        return {"success": False, "output": f"Not a folder: {root}"}
    suffix = str(extension or "").strip().lower().lstrip(".")
    wanted = max(1, min(int(limit or DEFAULT_LIMIT), MAX_LIMIT))

    matches: list[str] = []
    examined = 0
    stack: list[tuple[Path, int]] = [(root, 0)]
    try:
        while stack and len(matches) < wanted and examined < MAX_ENTRIES:
            current, depth = stack.pop()
            with os.scandir(current) as entries:
                for entry in entries:
                    examined += 1
                    if examined >= MAX_ENTRIES:
                        break
                    name = entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if depth + 1 > MAX_DEPTH or name.lower() in _SKIP_DIRS:
                            continue
                        stack.append((Path(entry.path), depth + 1))
                        continue
                    if needle not in name.lower():
                        continue
                    if suffix and not name.lower().endswith(f".{suffix}"):
                        continue
                    matches.append(entry.path)
                    if len(matches) >= wanted:
                        break
    except OSError as exc:
        if not matches:
            return {"success": False, "output": f"Could not search there: {exc}"}

    if not matches:
        return {
            "success": True,
            "output": f"No files matching '{query}' in {root}.",
            "data": {"files": [], "searched": examined, "truncated": examined >= MAX_ENTRIES},
        }
    shown = "\n".join(matches[:10])
    more = f"\n…and {len(matches) - 10} more" if len(matches) > 10 else ""
    return {
        "success": True,
        "output": f"Found {len(matches)} file(s):\n{shown}{more}",
        "data": {"files": matches, "searched": examined, "truncated": examined >= MAX_ENTRIES},
    }


def _battery_status(_ctx: ToolContext = None) -> dict:
    if not _is_windows():
        return {"success": False, "output": "Battery status is Windows only."}

    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    status = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return {"success": False, "output": "Could not read the battery status."}
    if status.BatteryLifePercent == 255:  # unknown / no battery
        return {"success": False, "output": "This machine reports no battery."}
    on_ac = status.ACLineStatus == 1
    percent = int(status.BatteryLifePercent)
    state = "plugged in" if on_ac else "on battery"
    output = f"Battery at {percent}%, {state}."
    if status.BatteryLifeTime != 0xFFFFFFFF and not on_ac:
        minutes = int(status.BatteryLifeTime) // 60
        output += f" About {minutes} minutes left."
    return {
        "success": True,
        "output": output,
        "data": {"percent": percent, "on_ac": on_ac},
    }


def _lock_workstation(_ctx: ToolContext = None) -> dict:
    if not _is_windows():
        return {"success": False, "output": "Locking the screen is Windows only."}
    if not ctypes.windll.user32.LockWorkStation():
        return {"success": False, "output": "Could not lock the screen."}
    return {"success": True, "output": "Locking the screen."}


def build_tools() -> list:
    return [
        Tool(
            name="open_folder",
            description=(
                "Open a folder in File Explorer. Accepts a path such as "
                "'Downloads' or 'C:\\Users\\me\\Documents'; defaults to the "
                "user's home folder."
            ),
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Folder path"}},
            },
            handler=_open_folder,
        ),
        Tool(
            name="search_files",
            description=(
                "Search for files by name inside a folder (default: the user's "
                "home folder). Searches a few levels deep and returns at most "
                "'limit' paths; filter with 'extension' (e.g. 'pdf')."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Part of the file name"},
                    "folder": {"type": "string", "description": "Where to search"},
                    "extension": {"type": "string", "description": "Only this extension"},
                    "limit": {"type": "integer", "description": "Max results (default 25)"},
                },
                "required": ["query"],
            },
            handler=_search_files,
        ),
        Tool(
            name="get_battery_status",
            description="Report the battery charge percentage and whether the laptop is plugged in.",
            parameters={"type": "object", "properties": {}},
            handler=_battery_status,
        ),
        Tool(
            name="lock_workstation",
            description="Lock the Windows workstation (same as Win+L).",
            parameters={"type": "object", "properties": {}},
            handler=_lock_workstation,
            # Screen lock interrupts whatever the user is doing; ask first.
            permission=PermissionLevel.CONFIRM,
        ),
    ]
