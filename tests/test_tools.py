import tempfile
from pathlib import Path

import pytest

from memory.database import Database
from memory.manager import MemoryManager
from tools import desktop
from tools.notes import build_tools as notes_tools
from tools.permissions import PermissionLevel
from tools.registry import Tool, ToolContext, ToolRegistry
from tools.shell import build_tools as shell_tools


def make_context(tmp_path):
    context = ToolContext()
    context.memory = MemoryManager(Database(Path(tmp_path) / "mem.db"))
    return context


def test_registry_validation_rejects_bad_args():
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="echo",
            description="echo",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=lambda text, _ctx: {"success": True, "output": text},
        )
    )
    result = registry.execute("echo", {"text": 123})
    assert result.success is False
    assert "string" in result.error
    result = registry.execute("echo", {})
    assert result.success is False
    assert "Missing required" in result.error


def test_unknown_tool_returns_error():
    registry = ToolRegistry()
    result = registry.execute("nope", {})
    assert result.success is False
    assert "not registered" in result.error


def test_confirmation_denied(tmp_path):
    context = make_context(tmp_path)
    denied = []
    context.confirm = lambda prompt: False
    registry = ToolRegistry(context)
    registry.register(
        Tool(
            name="sensitive",
            description="sensitive",
            parameters={"type": "object", "properties": {}},
            handler=lambda _ctx: {"success": True, "output": "ran"},
            permission=PermissionLevel.ASK,
        )
    )
    result = registry.execute("sensitive", {})
    assert result.success is False
    assert "denied" in result.error


def test_confirmation_approved(tmp_path):
    context = make_context(tmp_path)
    context.confirm = lambda prompt: True
    registry = ToolRegistry(context)
    registry.register(
        Tool(
            name="sensitive",
            description="sensitive",
            parameters={"type": "object", "properties": {}},
            handler=lambda _ctx: {"success": True, "output": "ran"},
            permission=PermissionLevel.ASK,
        )
    )
    result = registry.execute("sensitive", {})
    assert result.success is True


def test_tool_exception_reported(tmp_path):
    registry = ToolRegistry(make_context(tmp_path))
    registry.register(
        Tool(
            name="boom",
            description="boom",
            parameters={"type": "object", "properties": {}},
            handler=lambda _ctx: (_ for _ in ()).throw(RuntimeError("kaboom")),
        )
    )
    result = registry.execute("boom", {})
    assert result.success is False
    assert "kaboom" in result.error


def test_shell_tool_blocked_by_default(tmp_path):
    registry = ToolRegistry(make_context(tmp_path))
    # shell tools are only registered when enabled
    assert shell_tools(enabled=False) == []


def test_shell_blocklist(tmp_path):
    context = make_context(tmp_path)
    context.confirm = lambda prompt: True  # shell requires confirmation each time
    registry = ToolRegistry(context)
    for tool in shell_tools(enabled=True):
        registry.register(tool)
    result = registry.execute("run_shell_command", {"command": "format c:"})
    assert result.success is False
    assert "blocked" in result.output.lower()


def test_shell_requires_confirmation(tmp_path):
    context = make_context(tmp_path)
    registry = ToolRegistry(context)
    for tool in shell_tools(enabled=True):
        registry.register(tool)
    result = registry.execute("run_shell_command", {"command": "echo hi"})
    assert result.success is False
    assert "denied" in result.error


def test_notes_via_memory(tmp_path):
    registry = ToolRegistry(make_context(tmp_path))
    for tool in notes_tools():
        registry.register(tool)
    created = registry.execute("create_note", {"title": "Groceries", "content": "milk, eggs"})
    assert created.success is True
    note_id = created.data["note_id"]
    found = registry.execute("search_notes", {"query": "milk"})
    assert found.success is True
    assert found.data["notes"]
    updated = registry.execute("update_note", {"note_id": note_id, "content": "milk only"})
    assert updated.success is True
    deleted = registry.execute("delete_note", {"note_id": note_id})
    assert deleted.success is True


def test_window_matching_by_title_and_exe():
    from tools.windows import _window_matches

    chrome = r"C:\Program Files\Google\Chrome\chrome.exe"
    assert _window_matches("chrome", "Settings - Google Chrome", chrome)
    assert _window_matches("chrome.exe", "Settings - Google Chrome", chrome)
    assert _window_matches("visual studio code", "main.py - Visual Studio Code",
                           r"C:\...\Code.exe")
    assert not _window_matches("spotify", "Untitled - Notepad", r"C:\...\notepad.exe")
    assert not _window_matches("", "Untitled - Notepad", r"C:\...\notepad.exe")


def test_windows_tools_include_focus_and_list():
    from tools.windows import build_tools

    names = {tool.name for tool in build_tools()}
    assert {"focus_window", "list_open_windows"} <= names


def test_destructive_tools_require_confirmation():
    from tools.notes import build_tools as notes_build
    from tools.windows import build_tools as windows_build

    by_name = {t.name: t for t in windows_build() + notes_build() + desktop.build_tools()}
    assert by_name["close_application"].permission == PermissionLevel.CONFIRM
    assert by_name["delete_note"].permission == PermissionLevel.CONFIRM
    assert by_name["lock_workstation"].permission == PermissionLevel.CONFIRM
    assert by_name["open_folder"].permission == PermissionLevel.SAFE
    assert by_name["search_files"].permission == PermissionLevel.SAFE


class _Settings(dict):
    """Minimal stand-in for the app settings object (only .get is used)."""


def test_confirmed_tool_denied_does_not_run(tmp_path):
    calls = []
    context = make_context(tmp_path)
    context.settings = _Settings({"tools.confirm_destructive": True})
    context.confirm = lambda prompt: False
    registry = ToolRegistry(context)
    registry.register(
        Tool(
            name="delete_note",
            description="delete",
            parameters={"type": "object", "properties": {}},
            handler=lambda _ctx: calls.append(1) or {"success": True},
            permission=PermissionLevel.CONFIRM,
        )
    )
    result = registry.execute("delete_note", {})
    assert result.success is False
    assert "denied" in result.error
    assert calls == []


def test_search_files_finds_matches(tmp_path):
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "more-notes.md").write_text("hi", encoding="utf-8")
    (tmp_path / "other.log").write_text("x", encoding="utf-8")

    registry = ToolRegistry(make_context(tmp_path))
    for tool in desktop.build_tools():
        registry.register(tool)
    result = registry.execute("search_files", {"query": "notes", "folder": str(tmp_path)})
    assert result.success is True
    assert len(result.data["files"]) == 2

    filtered = registry.execute(
        "search_files", {"query": "notes", "folder": str(tmp_path), "extension": "md"}
    )
    assert [Path(p).name for p in filtered.data["files"]] == ["more-notes.md"]

    missing = registry.execute("search_files", {"query": "zzz", "folder": str(tmp_path)})
    assert missing.success is True
    assert missing.data["files"] == []


def test_open_folder_rejects_missing_path(tmp_path):
    from tools.desktop import _open_folder

    result = _open_folder(str(tmp_path / "does-not-exist"), None)
    assert result["success"] is False
    assert "No such folder" in result["output"]


def test_desktop_tool_schemas_are_valid():
    from tools.permissions import validate_parameters

    sample = {"query": "x", "text": "x", "path": "x"}
    for tool in desktop.build_tools():
        required = tool.parameters.get("required", [])
        validate_parameters(tool.parameters, {name: sample[name] for name in required})
        assert tool.description
        assert tool.parameters["type"] == "object"


def test_ollama_schema_shape():
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="get_current_time",
            description="time",
            parameters={"type": "object", "properties": {}},
            handler=lambda _ctx: {"success": True},
        )
    )
    schema = registry.schemas()[0]
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "get_current_time"


def _timers_registry(settings=None):
    from tools.timers import build_tools as timer_tools

    context = ToolContext()
    context.settings = settings
    registry = ToolRegistry(context)
    registry.register_many(timer_tools())
    registry.register_many(desktop.build_tools())
    return registry


class _ToolSettings:
    def __init__(self, mode="auto"):
        self._mode = mode

    def get(self, key, default=None):
        if key == "llm.tool_selection":
            return self._mode
        return default


def test_schemas_for_sends_nothing_for_small_talk():
    # Tool schemas are the bulk of the prompt and Ollama re-evaluates the
    # whole prompt whenever the user message changes (~19 s on this CPU).
    registry = _timers_registry(_ToolSettings())
    assert registry.schemas_for("Hello, how are you?") == []
    assert registry.schemas_for("what can you do for me") == []


def test_schemas_for_selects_only_matching_tools():
    registry = _timers_registry(_ToolSettings())
    names = {s["function"]["name"] for s in registry.schemas_for("set a timer for 5 minutes")}
    assert "set_timer" in names
    assert "type_text" not in names
    assert "get_battery_status" not in names


def test_schemas_for_all_mode_keeps_every_tool():
    registry = _timers_registry(_ToolSettings("all"))
    assert len(registry.schemas_for("hello")) == len(registry.schemas())


def test_schemas_for_is_case_insensitive():
    registry = _timers_registry(_ToolSettings())
    names = {s["function"]["name"] for s in registry.schemas_for("Lock my WORKSTATION")}
    assert "lock_workstation" in names
