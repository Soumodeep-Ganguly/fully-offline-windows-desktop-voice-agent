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


# ------------------------------------------------ browser / website helpers


def test_site_url_resolves_names_domains_and_searches():
    from tools.browser import _site_key, _site_url

    assert _site_key("open youtube for me") == "youtube"
    assert _site_url("youtube").startswith("https://www.youtube.com")
    assert _site_url("github.com") == "https://github.com"
    assert "search_query=lo-fi+beats" in _site_url("youtube", "lo-fi beats")
    assert _site_url("") is None


def test_open_website_uses_default_browser(monkeypatch):
    import tools.browser as browser

    opened = []
    monkeypatch.setattr(browser.webbrowser, "open", opened.append)
    result = browser._open_website("youtube", "", "", None)
    assert result["success"] is True
    assert opened == ["https://www.youtube.com"]


def test_open_website_launches_named_browser(monkeypatch):
    import tools.browser as browser

    monkeypatch.setattr(
        browser, "installed_browsers",
        lambda refresh=False: [browser.Browser("brave", "Brave", r"C:\brave\brave.exe")],
    )
    launched = []
    monkeypatch.setattr(browser, "_launch", lambda exe, url: launched.append((exe, url)))

    result = browser._open_website("youtube", "brave", "", None)
    assert result["success"] is True
    assert launched == [(r"C:\brave\brave.exe", "https://www.youtube.com")]
    assert "Brave" in result["output"]


def test_open_website_missing_browser_suggests_installed(monkeypatch):
    import tools.browser as browser

    monkeypatch.setattr(
        browser, "installed_browsers",
        lambda refresh=False: [
            browser.Browser("chrome", "Chrome", r"C:\chrome.exe"),
            browser.Browser("brave", "Brave", r"C:\brave.exe"),
        ],
    )
    result = browser._open_website("youtube", "firefox", "", None)
    assert result["success"] is False
    assert "Firefox" in result["output"]
    assert "Chrome" in result["output"] and "Brave" in result["output"]
    assert result["data"]["available"] == ["Chrome", "Brave"]


# --------------------------------------------------- file search + open_path


def test_name_matches_tolerates_speech_slips():
    from tools.desktop import _name_matches

    assert _name_matches("harry porter", "Harry.Potter.2001.1080p.mkv")
    assert not _name_matches("harry porter", "Harry.Styles.Concert.mkv")
    assert not _name_matches("", "anything.mkv")


def test_search_roots_skips_the_system_drive(monkeypatch):
    from tools import desktop

    monkeypatch.setattr(desktop, "_fixed_drives",
                        lambda: [Path("C:\\"), Path("D:\\"), Path("E:\\")])
    monkeypatch.setenv("SystemDrive", "C:")
    roots, scope = desktop._search_roots("")
    assert [str(r) for r in roots] == ["D:\\", "E:\\"]
    assert scope == ["D:\\", "E:\\"]


def test_open_path_refuses_programs(tmp_path):
    from tools import desktop

    exe = tmp_path / "evil.exe"
    exe.write_text("x", encoding="utf-8")
    result = desktop._open_path(str(exe), None)
    assert result["success"] is False
    assert "program" in result["output"].lower()


# ------------------------------------------------------- typing into windows


def test_type_text_sends_unicode_and_normalises_newlines(monkeypatch):
    from tools import system

    sent = []
    monkeypatch.setattr(system, "_send_unicode_text", sent.append)
    result = system._type_text("héllo 😀\r\nworld", None)
    assert result["success"] is True
    assert sent == ["héllo 😀\nworld"]


def test_type_text_rejects_overlong_text():
    from tools import system

    result = system._type_text("x" * (system._MAX_TEXT + 1), None)
    assert result["success"] is False
    assert "too long" in result["output"].lower()


def test_type_into_window_focuses_types_and_submits(monkeypatch):
    from tools import system, windows

    monkeypatch.setattr(system.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        windows, "_focus_window",
        lambda name, ctx: {"success": True, "output": "ok", "data": {"title": name}},
    )
    calls = []
    monkeypatch.setattr(system, "_send_unicode_text", lambda text: calls.append(("type", text)))
    monkeypatch.setattr(system, "_send_key", lambda vk: calls.append(("key", vk)))

    result = system._type_into_window("cats", "chrome", True, None)
    assert result["success"] is True
    assert calls == [("type", "cats"), ("key", system._VK["enter"])]
    assert result["data"]["window"] == "chrome"


def test_type_into_window_aborts_when_window_missing(monkeypatch):
    from tools import system, windows

    monkeypatch.setattr(
        windows, "_focus_window",
        lambda name, ctx: {"success": False, "output": "No open window found for 'slack'."},
    )
    typed = []
    monkeypatch.setattr(system, "_send_unicode_text", typed.append)

    result = system._type_into_window("hi", "slack", False, None)
    assert result["success"] is False
    assert typed == []


# ---------------------------------------------- window grouping (pure logic)


def test_window_summary_groups_by_application():
    from tools.windows import _app_name, _summarize_apps

    assert _app_name(r"C:\...\chrome.exe") == "Chrome"
    assert _app_name(r"C:\...\Code.exe") == "Visual Studio Code"

    rows = [
        {"title": "Inbox - Gmail", "exe": r"C:\...\chrome.exe"},
        {"title": "Docs - Google Chrome", "exe": r"C:\...\chrome.exe"},
        {"title": "main.py - Visual Studio Code", "exe": r"C:\...\Code.exe"},
    ]
    apps = _summarize_apps(rows)
    assert [a["name"] for a in apps] == ["Chrome", "Visual Studio Code"]
    assert len(apps[0]["titles"]) == 2


# ------------------------------------------------- new tools reach the model


def test_schemas_for_selects_new_tools():
    from tools import apps, browser, desktop, system, uia, windows

    context = ToolContext()
    context.settings = _ToolSettings()
    registry = ToolRegistry(context)
    registry.register_many(browser.build_tools())
    registry.register_many(desktop.build_tools())
    registry.register_many(system.build_tools())
    registry.register_many(uia.build_tools())
    registry.register_many(apps.build_tools())
    registry.register_many(windows.build_tools())

    def names(text):
        return {s["function"]["name"] for s in registry.schemas_for(text)}

    assert "open_website" in names("open youtube in firefox")
    assert "window_action" in names("minimize this window")
    assert "type_into_window" in names("type hello in notepad")
    assert "search_files" in names("do I have the harry potter movie downloaded")
    assert "open_path" in names("play the movie")
    assert "play_youtube" in names("play the first song there")
    assert "press_keys" in names("press control l")
    assert "ui_click" in names("click the sign in button")
    assert "send_whatsapp_message" in names("send a whatsapp message to mom")
    assert "vscode_type" in names("type hello in vs code")


def test_new_tool_schemas_are_valid():
    from tools import apps, browser, desktop, system, uia, windows
    from tools.permissions import validate_parameters

    samples = {
        "open_website": {"site": "youtube"},
        "play_youtube": {"query": "christmas songs"},
        "window_action": {"action": "minimize"},
        "open_path": {"path": "C:\\movie.mp4"},
        "type_into_window": {"text": "hi"},
        "press_keys": {"keys": "ctrl+l"},
        "click_at": {"x": 10, "y": 20},
        "ui_click": {"name": "Send"},
        "ui_read": {"name": "Address and search bar"},
        "send_whatsapp_message": {"contact": "Mom", "message": "hi"},
        "vscode_type": {"text": "hello"},
    }
    tools = (browser.build_tools() + desktop.build_tools()
             + system.build_tools() + uia.build_tools()
             + apps.build_tools() + windows.build_tools())
    for tool in tools:
        if tool.name not in samples:
            continue
        validate_parameters(tool.parameters, samples[tool.name])
        assert tool.parameters["type"] == "object"
        assert tool.description


def test_window_action_cannot_close_without_confirmation():
    # Closing must stay on close_application (CONFIRM), never a safe tool.
    from tools.windows import _ACTIONS, build_tools

    by_name = {t.name: t for t in build_tools()}
    assert "close" not in _ACTIONS
    assert by_name["window_action"].permission == PermissionLevel.SAFE
    assert by_name["close_application"].permission == PermissionLevel.CONFIRM


def test_open_website_reuses_browser_used_this_session(monkeypatch):
    import tools.browser as browser
    from tools.registry import ToolContext

    monkeypatch.setattr(
        browser, "installed_browsers",
        lambda refresh=False: [browser.Browser("chrome", "Chrome", r"C:\chrome.exe")],
    )
    launched = []
    monkeypatch.setattr(browser, "_launch", lambda exe, url: launched.append((exe, url)))
    monkeypatch.setattr(browser, "_navigate_open_window", lambda key, url: False)
    opened = []
    monkeypatch.setattr(browser.webbrowser, "open", opened.append)

    ctx = ToolContext()
    browser._open_website("youtube", "chrome", "", ctx)
    result = browser._open_website("youtube", "", "marjava song", ctx)

    assert result["success"] is True
    assert opened == []  # never fell back to the default browser
    assert launched[1] == (
        r"C:\chrome.exe",
        "https://www.youtube.com/results?search_query=marjava+song",
    )
    assert "Chrome" in result["output"]


def test_open_website_search_navigates_the_open_tab(monkeypatch):
    import tools.browser as browser

    monkeypatch.setattr(
        browser, "installed_browsers",
        lambda refresh=False: [browser.Browser("chrome", "Chrome", r"C:\chrome.exe")],
    )
    launched = []
    monkeypatch.setattr(browser, "_launch", lambda exe, url: launched.append((exe, url)))
    navigated = []
    monkeypatch.setattr(
        browser, "_navigate_open_window",
        lambda key, url: navigated.append((key, url)) or True,
    )

    result = browser._open_website("youtube", "chrome", "christmas song", None)

    assert result["success"] is True
    assert launched == []  # no new tab/window
    assert navigated == [
        ("chrome", "https://www.youtube.com/results?search_query=christmas+song"),
    ]
    assert result["data"]["reused"] is True
    assert "same tab" in result["output"]


def test_play_youtube_plays_first_result_in_open_tab(monkeypatch):
    import tools.browser as browser
    from tools.registry import ToolContext

    monkeypatch.setattr(browser, "_youtube_first_video", lambda query: "W_QigU6t9U0")
    monkeypatch.setattr(
        browser, "installed_browsers",
        lambda refresh=False: [browser.Browser("chrome", "Chrome", r"C:\chrome.exe")],
    )
    launched = []
    monkeypatch.setattr(browser, "_launch", lambda exe, url: launched.append((exe, url)))
    navigated = []
    monkeypatch.setattr(
        browser, "_navigate_open_window",
        lambda key, url: navigated.append((key, url)) or True,
    )

    ctx = ToolContext()
    ctx.last_browser = "chrome"
    result = browser._play_youtube("christmas song", "", ctx)

    assert result["success"] is True
    assert result["data"]["video_id"] == "W_QigU6t9U0"
    assert launched == []
    assert navigated == [
        ("chrome", "https://www.youtube.com/watch?v=W_QigU6t9U0&autoplay=1"),
    ]
    assert "Playing the first result" in result["output"]


def test_play_youtube_reports_when_nothing_is_found(monkeypatch):
    import tools.browser as browser

    monkeypatch.setattr(browser, "_youtube_first_video", lambda query: None)
    result = browser._play_youtube("asdkjhasd nonsense", "", None)
    assert result["success"] is False
    assert "couldn't find" in result["output"]


# --------------------------------------------------- input + UI automation


def test_press_keys_rejects_dangerous_combination(monkeypatch):
    import tools.system as system

    sent = []
    monkeypatch.setattr(system, "_send_hotkey", sent.append)
    result = system._press_keys("alt+f4", "", None)
    assert result["success"] is False
    assert sent == []


def test_press_keys_focuses_window_and_sends_combo(monkeypatch):
    import tools.system as system
    import tools.windows as windows

    monkeypatch.setattr(system.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        windows, "_focus_window",
        lambda name, ctx: {"success": True, "output": "ok"},
    )
    sent = []
    monkeypatch.setattr(system, "_send_hotkey", sent.append)

    result = system._press_keys("control+shift+p", "code", None)

    assert result["success"] is True
    assert sent == [["ctrl", "shift", "p"]]
    assert result["data"]["keys"] == ["ctrl", "shift", "p"]


def test_send_click_normalises_coordinates(monkeypatch):
    import tools.system as system

    monkeypatch.setattr(system, "_virtual_screen", lambda: (0, 0, 1920, 1080))
    monkeypatch.setattr(system.time, "sleep", lambda _s: None)
    batches = []
    monkeypatch.setattr(system, "_send_inputs", lambda batch: batches.extend(batch))

    system._send_click(960, 540)

    assert len(batches) == 3  # move + left down + left up
    move = batches[0].u.mi
    assert move.dwFlags & system._MOUSEEVENTF_ABSOLUTE
    assert abs(move.dx - 32768) < 40
    assert abs(move.dy - 32768) < 40


def test_click_at_focuses_window_and_clicks(monkeypatch):
    import tools.uia as uia
    import tools.windows as windows

    monkeypatch.setattr(uia.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        windows, "_focus_window",
        lambda name, ctx: {"success": True, "output": "ok"},
    )
    clicked = []
    monkeypatch.setattr(
        uia, "_send_click",
        lambda x, y, button, clicks: clicked.append((x, y, button, clicks)),
    )

    result = uia._click_at(10, 20, "right", 2, "notepad", None)

    assert result["success"] is True
    assert clicked == [(10, 20, "right", 2)]


def test_click_at_reports_bad_coordinates(monkeypatch):
    import tools.uia as uia

    def boom(x, y, button, clicks):
        raise ValueError("outside the screen")

    monkeypatch.setattr(uia, "_send_click", boom)
    result = uia._click_at(10, 10, "left", 1, "", None)
    assert result["success"] is False
    assert "outside" in result["output"]


def test_rename_assistant_changes_name_and_wake_phrase(tmp_path):
    from app.config import Settings
    from tools import system as system_tools

    context = make_context(tmp_path)
    context.settings = Settings(path=tmp_path / "config.json")
    rearmed = []
    context.on_agent_renamed = lambda: rearmed.append(True)

    result = system_tools._rename_assistant("  Max.  ", _ctx=context)

    assert result["success"] is True
    assert result["data"] == {"name": "Max", "wake_phrase": "Hey Max"}
    assert "Hey Max" in result["output"]
    assert context.settings.get("general.agent_name") == "Max"
    # The host was told to re-arm the wake listener for the new phrase.
    assert rearmed == [True]
    assert Settings(path=tmp_path / "config.json").wake_phrase == "Hey Max"


def test_rename_assistant_rejects_an_empty_name(tmp_path):
    from app.config import Settings
    from tools import system as system_tools

    context = make_context(tmp_path)
    context.settings = Settings(path=tmp_path / "config.json")

    result = system_tools._rename_assistant("   ", _ctx=context)

    assert result["success"] is False
    assert context.settings.agent_name == "Luna"


def test_rename_assistant_tool_is_registered_and_triggered():
    from tools import system as system_tools

    registry = ToolRegistry()
    registry.register_many(system_tools.build_tools())
    assert registry.get("rename_assistant").permission == PermissionLevel.SAFE
    names = {schema["function"]["name"]
             for schema in registry.schemas_for("your name is Max now")}
    assert "rename_assistant" in names


def test_ui_tools_explain_missing_uiautomation(monkeypatch):
    import tools.uia as uia

    monkeypatch.setattr(
        uia, "_load_uia",
        lambda: (None, "install uiautomation first"),
    )
    assert uia._ui_click("Send", "", "", None)["success"] is False
    read = uia._ui_read("", "", "", 10, None)
    assert read["success"] is False
    assert "uiautomation" in read["output"]


class _FakePatternId:
    InvokePattern = 1
    ValuePattern = 2


class _FakeAuto:
    PatternId = _FakePatternId


class _FakeInvokePattern:
    def __init__(self):
        self.invoked = False

    def Invoke(self):
        self.invoked = True


class _FakeControl:
    def __init__(self, name="Sign in", ctype="ButtonControl", value=""):
        self.Name = name
        self.ControlTypeName = ctype
        self.AutomationId = "id1"
        self.IsEnabled = True
        self.IsOffscreen = False
        self.BoundingRectangle = (0, 0, 100, 30)
        self._value = value
        self._invoke = _FakeInvokePattern()

    def GetPattern(self, pattern_id):
        if pattern_id == _FakePatternId.InvokePattern:
            return self._invoke
        if pattern_id == _FakePatternId.ValuePattern:
            return type("Value", (), {"Value": self._value})()
        raise RuntimeError("unsupported")

    def GetLegacyIAccessiblePattern(self):
        return type("Legacy", (), {"Value": self._value})()


def test_ui_click_invokes_named_control(monkeypatch):
    import tools.uia as uia

    control = _FakeControl()
    monkeypatch.setattr(uia, "_load_uia", lambda: (_FakeAuto(), ""))
    monkeypatch.setattr(uia, "_top_window", lambda auto, window: ("window", ""))
    monkeypatch.setattr(
        uia, "_find_control",
        lambda auto, win, name, control_type="": control,
    )

    result = uia._ui_click("Sign in", "", "", None)

    assert result["success"] is True
    assert control._invoke.invoked is True
    assert "Sign in" in result["output"]


def test_ui_read_returns_control_value(monkeypatch):
    import tools.uia as uia

    control = _FakeControl(
        name="Address and search bar", ctype="EditControl",
        value="https://example.com",
    )
    monkeypatch.setattr(uia, "_load_uia", lambda: (_FakeAuto(), ""))
    monkeypatch.setattr(uia, "_top_window", lambda auto, window: ("window", ""))
    monkeypatch.setattr(
        uia, "_find_control",
        lambda auto, win, name, control_type="": control,
    )

    result = uia._ui_read("Address and search bar", "", "", 25, None)

    assert result["success"] is True
    assert result["data"]["value"] == "https://example.com"
    assert "https://example.com" in result["output"]


# ------------------------------------------------------- app keyboard recipes


def test_send_whatsapp_requires_an_open_window(monkeypatch):
    import tools.apps as apps

    monkeypatch.setattr(apps, "_find_app_window", lambda *fragments: None)
    result = apps._send_whatsapp_message("Mom", "hello", False, None)
    assert result["success"] is False
    assert "isn't open" in result["output"]


def test_send_whatsapp_dry_run_opens_chat_without_sending(monkeypatch):
    import tools.apps as apps
    import tools.system as system

    monkeypatch.setattr(apps.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        apps, "_find_app_window",
        lambda *fragments: {"hwnd": 1, "title": "WhatsApp", "exe": "WhatsApp.exe"},
    )
    monkeypatch.setattr(apps, "_focus_app", lambda fragment, ctx: (True, "ok"))
    typed, hotkeys, keys, clicks = [], [], [], []
    monkeypatch.setattr(system, "_send_unicode_text", typed.append)
    monkeypatch.setattr(system, "_send_hotkey", hotkeys.append)
    monkeypatch.setattr(system, "_send_key", keys.append)
    monkeypatch.setattr(apps, "_send_click", lambda *args: clicks.append(args))

    result = apps._send_whatsapp_message("Mom", "hello", True, None)

    assert result["success"] is True
    assert "dry run" in result["output"]
    assert typed == ["Mom"]  # only the search text, not the message
    assert clicks == []
    assert keys == [system._VK["enter"], system._VK["esc"]]


def test_send_whatsapp_sends_message_through_the_composer(monkeypatch):
    import tools.apps as apps
    import tools.system as system

    monkeypatch.setattr(apps.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        apps, "_find_app_window",
        lambda *fragments: {"hwnd": 1, "title": "WhatsApp", "exe": "WhatsApp.exe"},
    )
    monkeypatch.setattr(apps, "_focus_app", lambda fragment, ctx: (True, "ok"))
    monkeypatch.setattr(apps, "_window_rect", lambda hwnd: (0, 0, 1000, 800))
    typed, hotkeys, keys, clicks = [], [], [], []
    monkeypatch.setattr(system, "_send_unicode_text", typed.append)
    monkeypatch.setattr(system, "_send_hotkey", hotkeys.append)
    monkeypatch.setattr(system, "_send_key", keys.append)
    monkeypatch.setattr(apps, "_send_click", lambda *args: clicks.append(args))

    result = apps._send_whatsapp_message("Mom", "hello", False, None)

    assert result["success"] is True
    assert typed == ["Mom", "hello"]
    assert clicks == [(500, 800 - 48)]
    assert keys == [system._VK["enter"], system._VK["esc"],
                    system._VK["enter"]]


def test_vscode_type_opens_file_jumps_to_line_and_saves(monkeypatch):
    import tools.apps as apps
    import tools.system as system

    monkeypatch.setattr(apps.time, "sleep", lambda _s: None)
    monkeypatch.setattr(apps, "_ensure_vscode", lambda file, ctx: ({"hwnd": 1}, ""))
    typed, hotkeys, keys = [], [], []
    monkeypatch.setattr(system, "_send_unicode_text", typed.append)
    monkeypatch.setattr(system, "_send_hotkey", hotkeys.append)
    monkeypatch.setattr(system, "_send_key", keys.append)

    result = apps._vscode_type("print(1)", "main.py", 10, True, None)

    assert result["success"] is True
    assert typed == ["main.py", "10", "print(1)"]
    assert ["ctrl", "p"] in hotkeys
    assert ["ctrl", "g"] in hotkeys
    assert ["ctrl", "s"] in hotkeys
    assert keys == [system._VK["enter"], system._VK["enter"]]


def test_vscode_type_reports_missing_editor(monkeypatch):
    import tools.apps as apps

    monkeypatch.setattr(
        apps, "_ensure_vscode",
        lambda file, ctx: (None, "VS Code isn't installed."),
    )
    result = apps._vscode_type("hello", "", None, False, None)
    assert result["success"] is False
    assert "installed" in result["output"]


def test_send_hotkey_holds_modifier_and_releases_in_reverse(monkeypatch):
    import tools.system as system

    events = []
    monkeypatch.setattr(system, "_key_input", lambda vk, scan, flags: (vk, flags))
    monkeypatch.setattr(system, "_send_inputs", lambda batch: events.extend(batch))
    monkeypatch.setattr(system.time, "sleep", lambda _s: None)

    system._send_hotkey(["ctrl", "l"])

    assert events == [
        (0x11, 0),
        (ord("L"), 0),
        (ord("L"), system._KEYEVENTF_KEYUP),
        (0x11, system._KEYEVENTF_KEYUP),
    ]


def test_alias_exe_outside_path_resolves_to_installed_app(tmp_path, monkeypatch):
    # "vs code" maps to code.exe, which is not on PATH on a normal install.
    import tools.windows as windows

    target = tmp_path / "Programs" / "Microsoft VS Code" / "Code.exe"
    target.parent.mkdir(parents=True)
    target.write_text("", encoding="utf-8")
    monkeypatch.setattr(windows.shutil, "which", lambda _name: None)
    monkeypatch.setattr(windows, "_find_start_menu_app", lambda _name: None)
    monkeypatch.setattr(windows, "_COMMON_DIRS", [tmp_path])

    assert windows._resolve_target("vs code") == str(target)
    assert windows._resolve_target("vscode") == str(target)


def test_search_files_looks_in_downloads_before_the_rest_of_the_drive(tmp_path):
    import tools.desktop as desktop

    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    wanted = downloads / "Holiday.Movie.2019.mkv"
    wanted.write_bytes(b"x")
    elsewhere = tmp_path / "zzz"
    elsewhere.mkdir()
    (elsewhere / "Holiday.Movie.2020.mkv").write_bytes(b"x")

    result = desktop._search_files("holiday movie", folder=str(tmp_path), limit=1)

    assert result["success"] is True
    assert result["data"]["files"] == [str(wanted)]
