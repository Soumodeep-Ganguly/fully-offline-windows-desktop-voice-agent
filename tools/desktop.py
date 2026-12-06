"""Desktop helper tools — folders, file search, battery, workstation lock.

Everything here is local and dependency-free: `ctypes` for the two Windows
system calls, `os` for the filesystem. The Python side never runs a shell, and
the file search is bounded (depth + entries examined + result limit) so a
command like "find every .pdf" cannot hang the assistant.
"""

from __future__ import annotations

import ctypes
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

from tools.permissions import PermissionLevel
from tools.registry import ToolContext, Tool

DEFAULT_LIMIT = 25
MAX_LIMIT = 100
MAX_DEPTH = 8
MAX_ENTRIES = 400_000
# A whole second drive is potentially huge; stop and say what was covered.
MAX_SECONDS = 20.0

# Names the user is unlikely to mean and that would match far too much.
_MEDIA_EXTS = {
    "mkv", "mp4", "avi", "mov", "wmv", "webm", "mpg", "mpeg", "m4v",
    "mp3", "flac", "wav", "aac", "m4a", "opus", "ogg",
}

# Never launched directly — these can run code, so they go through
# open_application (with its own resolution) instead.
_NO_DIRECT_OPEN = {
    ".exe", ".bat", ".cmd", ".com", ".scr", ".msi", ".ps1", ".vbs",
    ".js", ".jse", ".wsf", ".reg", ".lnk", ".url",
}

# Where downloaded media and documents actually live. Visiting these before
# the rest of a drive keeps a full-drive search inside its time budget.
_PREFERRED_DIRS = ("Downloads", "Videos", "Movies", "Media", "Music",
                   "Desktop", "Documents")

_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")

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


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_SPLIT.split(str(text or "").lower()) if t]


def _name_matches(query: str, filename: str, threshold: float = 0.82) -> bool:
    """Loose file-name match, tolerant of speech-recognition slips.

    ``"harry porter"`` finds ``Harry.Potter.2001.1080p.mkv``: every query
    word must appear (or nearly appear) in the file name, and the words need
    not be adjacent or spelled exactly.
    """
    wanted = _tokens(query)
    have = _tokens(filename)
    if not wanted or not have:
        return False
    if "".join(wanted) in "".join(have):
        return True
    for token in wanted:
        if len(token) < 2:
            continue
        if any(token == word or token in word or word in token for word in have):
            continue
        if any(SequenceMatcher(None, token, word).ratio() >= threshold for word in have):
            continue
        return False
    return True


def _fixed_drives() -> list[Path]:
    """Local fixed disks only.

    Uses GetLogicalDrives/GetDriveType so removable and network drives are
    left alone (they can be slow or offline).
    """
    if not _is_windows():
        return []
    try:
        kernel32 = ctypes.windll.kernel32
        mask = kernel32.GetLogicalDrives()
    except Exception:  # noqa: BLE001 - best effort
        return []
    drives = []
    for index in range(26):
        if not mask & (1 << index):
            continue
        letter = f"{chr(65 + index)}:\\"
        # DRIVE_FIXED == 3
        if kernel32.GetDriveTypeW(ctypes.c_wchar_p(letter)) != 3:
            continue
        drives.append(Path(letter))
    return drives


def _search_roots(folder: str) -> tuple[list[Path], list[str]]:
    """Where to look, plus a spoken description of the scope.

    An explicit folder wins. Otherwise every fixed drive except the Windows
    drive is searched, which is what "check if I have X downloaded" means on
    a machine with a separate data drive. With only one drive, fall back to
    the user's home folder so the search stays quick.
    """
    if str(folder or "").strip():
        root = _expand(folder)
        return ([root] if root.is_dir() else []), [str(root)]
    system_drive = os.environ.get("SystemDrive", "C:").rstrip("\\").upper()
    others = [d for d in _fixed_drives()
              if d.drive.rstrip("\\").upper() != system_drive]
    if others:
        return others, [str(d) for d in others]
    home = Path.home()
    return [home], [str(home)]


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
    needle = str(query or "").strip()
    if not needle:
        return {"success": False, "output": "What should I look for?"}
    roots, scope = _search_roots(folder)
    if not roots:
        return {"success": False, "output": f"Not a folder: {folder}"}
    suffix = str(extension or "").strip().lower().lstrip(".")
    wanted = max(1, min(int(limit or DEFAULT_LIMIT), MAX_LIMIT))
    deadline = time.monotonic() + MAX_SECONDS

    matches: list[str] = []
    seen: set[str] = set()
    examined = 0
    timed_out = False
    stack: list[tuple[Path, int]] = [(root, 0) for root in roots]
    # LIFO: pushing these last means they are scanned first, before a large
    # drive can exhaust the time budget without reaching the media folders.
    for root in roots:
        for name in _PREFERRED_DIRS:
            candidate = root / name
            try:
                if candidate.is_dir():
                    stack.append((candidate, 0))
            except OSError:
                continue
    while stack and len(matches) < wanted and examined < MAX_ENTRIES:
        if time.monotonic() > deadline:
            timed_out = True
            break
        current, depth = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    examined += 1
                    if examined >= MAX_ENTRIES:
                        break
                    name = entry.name
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth + 1 > MAX_DEPTH or name.lower() in _SKIP_DIRS:
                                continue
                            stack.append((Path(entry.path), depth + 1))
                            continue
                    except OSError:
                        continue
                    if not _name_matches(needle, name):
                        continue
                    if suffix and not name.lower().endswith(f".{suffix}"):
                        continue
                    key = entry.path.lower()
                    if key in seen:
                        continue  # a preferred folder is also seen on its drive
                    seen.add(key)
                    matches.append(entry.path)
                    if len(matches) >= wanted:
                        break
        except OSError:
            continue  # an unreadable folder must not abort the whole search

    where = ", ".join(scope)
    data = {
        "files": matches,
        "searched": examined,
        "scope": scope,
        "truncated": timed_out or examined >= MAX_ENTRIES,
    }
    if not matches:
        note = " (I stopped early, so there could be more elsewhere.)" if data["truncated"] else ""
        return {
            "success": True,
            "output": f"No, I couldn't find anything matching '{needle}' in {where}.{note}",
            "data": data,
        }
    shown = "\n".join(matches[:10])
    more = f"\n…and {len(matches) - 10} more" if len(matches) > 10 else ""
    note = " (search stopped early, so there could be more)" if timed_out else ""
    return {
        "success": True,
        "output": f"Yes — found {len(matches)} file(s):\n{shown}{more}{note}",
        "data": data,
    }


def _open_path(path: str, _ctx: ToolContext = None) -> dict:
    """Open a file or folder with its default app (plays a found movie)."""
    raw = str(path or "").strip()
    if not raw:
        return {"success": False, "output": "Which file should I open?"}
    if not _is_windows():
        return {"success": False, "output": "Opening files is Windows only."}
    target = _expand(raw)
    if not target.exists():
        return {"success": False, "output": f"I can't find that path: {target}"}
    if target.is_file() and target.suffix.lower() in _NO_DIRECT_OPEN:
        return {
            "success": False,
            "output": ("That looks like a program, not media — I'll open it with "
                       "open_application instead."),
        }
    try:
        os.startfile(str(target))  # type: ignore[attr-defined]  # Windows only
    except Exception as exc:  # noqa: BLE001 - tool boundary
        return {"success": False, "output": f"Could not open it: {exc}"}
    verb = "Playing" if target.suffix.lower().lstrip(".") in _MEDIA_EXTS else "Opening"
    return {
        "success": True,
        "output": f"{verb} {target.name}.",
        "data": {"path": str(target)},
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
                "Search the PC for files by name — use this for questions like "
                "'do I have the Harry Potter movie downloaded?'. With no "
                "'folder' it searches every local drive except the Windows "
                "drive; matching tolerates near-miss spelling ('porter' finds "
                "'potter'). Filter with 'extension' (e.g. 'mkv')."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Words from the file name"},
                    "folder": {"type": "string",
                               "description": "Optional folder to search instead of all data drives"},
                    "extension": {"type": "string", "description": "Only this extension"},
                    "limit": {"type": "integer", "description": "Max results (default 25)"},
                },
                "required": ["query"],
            },
            handler=_search_files,
        ),
        Tool(
            name="open_path",
            description=(
                "Open a specific file or folder with its default program — use "
                "the path search_files returned to play a movie, song or video. "
                "Executables are refused; use open_application for those."
            ),
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Full path to open"}},
                "required": ["path"],
            },
            handler=_open_path,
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
