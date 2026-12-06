"""ToolRegistry — the only way tools execute.

* every tool declares name, description, JSON schema, permission level and
  a confirmation requirement;
* arguments are validated against the schema before any handler runs;
* confirmation is enforced via a context callback (the UI shows a dialog);
* the LLM can never execute arbitrary Python or unrestricted shell here.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from tools.permissions import (
    BLOCKED_TOOLS,
    PermissionDenied,
    PermissionLevel,
    ToolArgumentError,
    ToolNotFound,
    validate_parameters,
)

ToolHandler = Callable[..., dict[str, Any]]

# Words that make a tool worth offering for an utterance. Every schema sent
# costs prompt-evaluation time on CPU (all 28 together were ~2300 tokens, i.e.
# ~19 s of re-reading per turn because the user message always changes), so
# only the tools a request could plausibly need are sent. A tool missing from
# this map falls back to the words of its own name.
_TOOL_TRIGGERS: dict[str, tuple[str, ...]] = {
    "search_files": ("file", "files", "folder", "folders", "find", "locate",
                     "document", "documents", "pdf", "movie", "movies",
                     "video", "videos", "song", "songs", "download",
                     "downloaded"),
    "open_path": ("open", "play", "file", "files", "path", "folder",
                  "movie", "video", "song", "media", "download", "downloaded"),
    "set_timer": ("timer", "timers", "remind", "reminder", "reminders",
                  "alarm", "countdown", "minute", "minutes", "second",
                  "seconds", "hour", "hours"),
    "list_timers": ("timer", "timers", "reminder", "reminders", "running"),
    "cancel_timer": ("cancel", "timer", "timers", "reminder", "reminders"),
    "media_control": ("play", "pause", "resume", "next", "skip", "previous",
                      "volume", "mute", "unmute", "louder", "quieter",
                      "music", "song", "track", "media", "audio"),
    "open_application": ("open", "launch", "start", "run", "application",
                         "app", "program"),
    "launch_application": ("open", "launch", "start", "run", "application",
                           "app", "program"),
    "close_application": ("close", "quit", "exit", "kill", "application",
                          "app", "program"),
    "focus_window": ("focus", "switch", "window", "windows", "activate"),
    "window_action": ("minimize", "minimise", "maximize", "maximise",
                      "restore", "focus", "switch", "window", "windows",
                      "active", "foreground"),
    "open_folder": ("folder", "explorer", "directory", "downloads",
                    "documents"),
    "open_url": ("url", "website", "site", "link", "browse", "browser"),
    "open_website": ("website", "websites", "site", "sites", "web", "browser",
                     "browsers", "browse", "url", "link", "internet", "online",
                     "search", "google", "youtube", "gmail", "github",
                     "whatsapp", "netflix", "spotify", "chatgpt", "open"),
    "play_youtube": ("play", "youtube", "song", "songs", "music", "track",
                     "tracks", "video", "videos", "watch", "first", "listen"),
    "create_note": ("note", "notes", "jot", "memo"),
    "update_note": ("note", "notes", "update", "edit"),
    "delete_note": ("note", "notes", "delete", "remove", "erase"),
    "search_notes": ("note", "notes", "search"),
    "save_memory": ("remember", "memorize", "memory"),
    "search_memory": ("memory", "memories", "recall", "remember"),
    "write_clipboard": ("clipboard", "copy", "paste"),
    "read_clipboard": ("clipboard", "copy", "paste"),
    "type_text": ("type", "typewrite", "write", "insert"),
    "type_into_window": ("type", "typewrite", "insert", "search", "enter",
                         "window", "app", "application"),
    "press_key": ("press", "key", "keys", "hit", "hotkey", "shortcut"),
    "rename_assistant": ("name", "named", "rename", "renamed", "called",
                         "call", "yourself", "your"),
    "press_keys": ("press", "keys", "hotkey", "shortcut", "combination",
                   "combo", "ctrl", "alt", "shift"),
    "click_at": ("click", "mouse", "tap", "coordinate", "coordinates",
                 "pointer"),
    "ui_click": ("click", "button", "link", "menu", "checkbox", "select",
                 "press", "control", "ui"),
    "ui_read": ("read", "label", "value", "control", "screen", "window",
                "text", "data"),
    "send_whatsapp_message": ("whatsapp", "message", "messages", "send",
                              "chat", "reply", "contact"),
    "vscode_type": ("vscode", "editor", "code", "type", "write", "file",
                    "line", "save"),
    "lock_workstation": ("lock", "workstation"),
    "get_battery_status": ("battery", "charge", "charging", "plugged"),
    "get_system_info": ("system", "cpu", "ram", "specs", "hardware"),
    "get_current_time": ("time", "clock", "hour", "now"),
    "get_current_date": ("date", "day", "today", "calendar"),
    "list_open_windows": ("windows", "running", "list"),
    "get_active_window": ("window", "active", "focused", "current"),
}

_WORD = re.compile(r"[a-z0-9']+")


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    permission: PermissionLevel = PermissionLevel.SAFE
    requires_confirmation: bool = False

    def to_ollama_schema(self) -> dict[str, Any]:
        """JSON schema in the shape Ollama's tools API expects."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolContext:
    """Per-execution context injected into every tool handler.

    Attributes are populated by the Application; handlers use them to reach
    memory, settings, timers, and (rarely) to request UI confirmation.
    """

    def __init__(self) -> None:
        self.memory: Any = None
        self.settings: Any = None
        self.timers: Any = None
        # Browser used most recently this session, so a follow-up ("search
        # that on YouTube") reuses Chrome instead of the default browser.
        self.last_browser: str = ""
        self.confirm: Callable[[str], bool] = lambda prompt: False
        self.log: Callable[[str], None] = lambda _msg: None
        # Called after the assistant's name changes at runtime, so the host
        # can re-arm anything that embedded it (the wake-word listener).
        self.on_agent_renamed: Callable[[], None] = lambda: None


@dataclass
class ToolResult:
    success: bool
    output: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "output": self.output,
            "data": self.data,
            "error": self.error,
        }


class ToolRegistry:
    def __init__(self, context: ToolContext | None = None) -> None:
        self.context = context or ToolContext()
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def register_many(self, tools: list[Tool]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> Tool:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFound(f"Tool '{name}' is not registered")
        return tool

    def list_tools(self) -> list[Tool]:
        return sorted(self._tools.values(), key=lambda t: t.name)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.to_ollama_schema() for t in self.list_tools()]

    def schemas_for(self, transcript: str) -> list[dict[str, Any]]:
        """Schemas only for the tools this utterance could need.

        On a CPU the tool schemas dominate prompt evaluation, and Ollama
        re-evaluates the whole prompt whenever the user message changes — so
        sending all of them costs ~19 s on *every* turn. Conversational input
        ("hi, how are you?") matches nothing and therefore sends no tools at
        all. ``llm.tool_selection`` set to ``all`` restores the old behavior
        of sending every schema.
        """
        settings = getattr(self.context, "settings", None)
        if settings is not None and settings.get("llm.tool_selection", "auto") != "auto":
            return self.schemas()
        words = set(_WORD.findall((transcript or "").lower()))
        if not words:
            return []
        chosen = []
        for tool in self.list_tools():
            triggers = _TOOL_TRIGGERS.get(tool.name) or tuple(tool.name.split("_"))
            if words.intersection(triggers):
                chosen.append(tool.to_ollama_schema())
        return chosen

    def tool_names(self) -> list[str]:
        return [t.name for t in self.list_tools()]

    # ------------------------------------------------------------ execution

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        require_confirmation: bool | None = None,
    ) -> ToolResult:
        try:
            tool = self.get(name)
        except ToolNotFound as exc:
            return ToolResult(False, error=str(exc))
        if tool.name in BLOCKED_TOOLS:
            return ToolResult(False, error="Tool is blocked")

        try:
            validate_parameters(tool.parameters, args or {})
        except ToolArgumentError as exc:
            return ToolResult(False, error=str(exc))

        needs_confirm = tool.requires_confirmation
        if require_confirmation is not None:
            needs_confirm = require_confirmation
        elif self.context.settings is not None:
            if self.context.settings.get("tools.confirm_destructive", True) and tool.permission == PermissionLevel.CONFIRM:
                needs_confirm = True

        if needs_confirm or tool.permission == PermissionLevel.ASK:
            prompt = f"Allow LocalVoiceAgent to run '{tool.name}'?"
            if args:
                prompt += f"\nArguments: {args}"
            try:
                if not self.context.confirm(prompt):
                    raise PermissionDenied(f"User denied '{tool.name}'")
            except PermissionDenied as exc:
                return ToolResult(False, error=str(exc))

        started = time.monotonic()
        try:
            result = tool.handler(**args, _ctx=self.context)
        except Exception as exc:  # noqa: BLE001 - tool boundary
            duration = int((time.monotonic() - started) * 1000)
            if self.context.memory is not None:
                self.context.memory.record_tool_execution(
                    name, args, False, error=str(exc), duration_ms=duration
                )
            return ToolResult(False, error=str(exc))

        duration = int((time.monotonic() - started) * 1000)
        if not isinstance(result, dict):
            result = {"success": True, "output": str(result)}
        result.setdefault("success", True)
        result.setdefault("output", result.get("output") or "")
        result.setdefault("data", {})
        result.setdefault("error", "")
        if self.context.memory is not None:
            self.context.memory.record_tool_execution(
                name, args, bool(result.get("success")),
                output=str(result.get("output")) or None,
                error=str(result.get("error")) or None,
                duration_ms=duration,
            )
        if self.context.log:
            self.context.log(f"tool '{name}' -> {'ok' if result['success'] else 'error'} ({duration}ms)")
        return ToolResult(
            success=bool(result["success"]),
            output=str(result.get("output") or ""),
            data=result.get("data") or {},
            error=str(result.get("error") or ""),
        )
