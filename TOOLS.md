# Tool reference

Every capability the assistant can act on is a registered tool. The LLM never
runs code directly: it emits a tool name plus JSON arguments, and
`ToolRegistry.execute` (`tools/registry.py`) validates, confirms and runs it.

34 tools are defined; **33 are registered at startup** and `run_shell_command`
is registered only when `tools.shell_enabled` is on (default: off).

`*` marks a required argument. Argument types are the ones declared in the
JSON schema and enforced by `tools/permissions.py:validate_parameters`.

## Permission levels

| Level | Behaviour |
| --- | --- |
| `safe` | Runs immediately. Read-only or benign. |
| `confirm` | Asks before running when **Settings → Tools → Confirm destructive actions** (`tools.confirm_destructive`, default on) is enabled. |
| `ask` | Always asks, regardless of that setting. |

Arguments named `--force`, `-f`, `--yes`, `-y` or `--no-input` are rejected for
every tool, and `BLOCKED_TOOLS` in `tools/permissions.py` is a hard deny-list
(currently empty).

## Windows apps and windows — `tools/windows.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `open_application` | safe | `name*` (string) — app name, `.exe`, or full path |
| `launch_application` | safe | `name*` (string) — alias for `open_application` |
| `close_application` | **confirm** | `name*` (string) — sends a close request to its windows |
| `get_active_window` | safe | none |
| `focus_window` | safe | `name*` (string) — app name or title fragment |
| `window_action` | safe | `action*` (string) — `minimize`, `maximize`, `restore`, `focus`; `name` (string) — app/title fragment, empty = active window |
| `list_open_windows` | safe | none |

`window_action` never closes a window: use `close_application` (which is
`confirm`) so closing keeps its confirmation and cannot discard unsaved work
silently.

## System, keyboard and memory — `tools/system.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `get_current_time` | safe | none |
| `get_current_date` | safe | none |
| `get_system_info` | safe | none — OS, CPU, RAM, GPU |
| `type_text` | safe | `text*` (string) — typed into the focused window as Unicode, max 2000 chars |
| `type_into_window` | safe | `text*` (string), `window` (string — app/title fragment, empty = focused), `press_enter` (boolean — submit a search) |
| `press_key` | safe | `key*` (string) — e.g. `enter`, `tab`, `esc`, `up`, or a single character |
| `save_memory` | safe | `content*` (string) — persists a fact the user asks to remember |
| `search_memory` | safe | `query*` (string) — returns up to 10 matches |

## Desktop helpers — `tools/desktop.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `open_folder` | safe | `path` (string) — defaults to the user's home folder |
| `search_files` | safe | `query*` (string), `folder` (string, default: every local drive except the Windows drive), `extension` (string, e.g. `pdf`), `limit` (integer, default 25, max 100) |
| `open_path` | safe | `path*` (string) — opens a file/folder with its default app (refuses programs) |
| `get_battery_status` | safe | none — percentage, AC/battery, time left |
| `lock_workstation` | **confirm** | none — same as `Win+L` |

`search_files` is bounded: 8 directory levels, 400 000 entries examined and a
20 s time budget, and it skips noise directories (`node_modules`, `AppData`,
`Windows`, `.git`, `.venv`, …) so a broad query cannot stall the agent. With no
`folder` it searches the fixed data drives (leaving the OS drive alone), and it
tolerates near-miss spellings such as `porter` → `potter`. `open_path` refuses
executables and scripts; those go through `open_application`.

## Notes — `tools/notes.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `create_note` | safe | `title*` (string), `content` (string) |
| `search_notes` | safe | `query*` (string) |
| `update_note` | safe | `note_id*` (integer), `content*` (string) |
| `delete_note` | **confirm** | `note_id*` (integer) |

Notes live in the same SQLite database as memories (`kind='note'`); deletion is
permanent, hence the confirmation.

## Timers — `tools/timers.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `set_timer` | safe | `seconds` (number), `duration` (string, e.g. `5 minutes`), `label` (string) — give either time form |
| `list_timers` | safe | none |
| `cancel_timer` | safe | `timer_id` (integer) — omit to cancel all running timers |

Timers persist across restarts and announce themselves with a tray balloon
plus a spoken alert.

## Clipboard and media — `tools/clipboard.py`, `tools/media.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `read_clipboard` | safe | none |
| `write_clipboard` | safe | `text*` (string) |
| `media_control` | safe | `action*` (string) — `play_pause`, `next`, `previous`, `stop`, `mute`, `volume_up`, `volume_down` |

`media_control` sends one Windows virtual-key tap, so it works with whichever
player has focus and needs no per-app integration.

## Browser — `tools/browser.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `open_website` | safe | `site*` (string — site name, domain or URL), `browser` (string — `chrome`, `brave`, `firefox`, `edge`…; empty = reuse the browser used this session, else default), `query` (string — optional on-site search; reuses the open tab) |
| `play_youtube` | safe | `query*` (string — song/artist/video to search for), `browser` (string — empty = the browser used this session) |
| `open_url` | safe | `url*` (string) — `http(s)` URL or bare domain; anything else is rejected |

`open_website` knows common sites by name (`youtube`, `gmail`, `whatsapp`,
`github`, `netflix`, `spotify`, `chatgpt`, …) and turns "open youtube for me"
or "search youtube for lo-fi" into the right URL. A follow-up search focuses the
open browser window and navigates the **current tab** (Ctrl+L) instead of
opening another one; explicit "open" requests still launch the browser. When a
named browser is not installed it lists the ones that are, so the assistant can
ask which to use instead of failing silently.

`play_youtube` scrapes the first `videoId` from YouTube's results page for the
query, then opens `watch?v=<id>&autoplay=1` in the same tab. It is the right
tool for "play christmas songs" / "play the first song there"; `media_control`
only sends play/pause/next keys and `open_path` is for local files.

## Shell — `tools/shell.py` (opt-in)

| Tool | Permission | Arguments |
| --- | --- | --- |
| `run_shell_command` | **ask** | `command*` (string), `timeout` (number), `cwd` (string) |

Registered only when `tools.shell_enabled` is on. It always prompts, rejects
the blocked flags above, and pattern-matches known destructive commands
(`format`, `rm -rf`, …). Leave it off unless you need it.

## Adding a tool

1. Build `Tool(...)` objects in a `build_tools()` function in `tools/<area>.py`,
   with a precise `description` and a JSON schema for every argument — the LLM
   only sees that description and schema.
2. Pick the right `PermissionLevel`; use `CONFIRM` (or `ASK` for irreversible
   or shell-level actions) rather than relying on the model to be careful.
3. Register the module in `Application._build_tools`
   (`app/application.py`).
4. Add a test in `tests/test_tools.py` covering the argument path and, for
   `CONFIRM`/`ASK` tools, that a denied confirmation never runs the handler.
5. Update this file.
