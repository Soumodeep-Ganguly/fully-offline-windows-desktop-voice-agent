# Tool reference

Every capability the assistant can act on is a registered tool. The LLM never
runs code directly: it emits a tool name plus JSON arguments, and
`ToolRegistry.execute` (`tools/registry.py`) validates, confirms and runs it.

29 tools are defined; **28 are registered at startup** and `run_shell_command`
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
| `list_open_windows` | safe | none |

Closing a window can discard unsaved work, hence the confirmation.

## System, keyboard and memory — `tools/system.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `get_current_time` | safe | none |
| `get_current_date` | safe | none |
| `get_system_info` | safe | none — OS, CPU, RAM, GPU |
| `type_text` | safe | `text*` (string) — typed into the focused window, max 2000 chars |
| `press_key` | safe | `key*` (string) — e.g. `enter`, `tab`, `esc`, `up`, or a single character |
| `save_memory` | safe | `content*` (string) — persists a fact the user asks to remember |
| `search_memory` | safe | `query*` (string) — returns up to 10 matches |

## Desktop helpers — `tools/desktop.py`

| Tool | Permission | Arguments |
| --- | --- | --- |
| `open_folder` | safe | `path` (string) — defaults to the user's home folder |
| `search_files` | safe | `query*` (string), `folder` (string, default home), `extension` (string, e.g. `pdf`), `limit` (integer, default 25, max 100) |
| `get_battery_status` | safe | none — percentage, AC/battery, time left |
| `lock_workstation` | **confirm** | none — same as `Win+L` |

`search_files` is bounded: 5 directory levels, 20 000 entries examined, and it
skips noise directories (`node_modules`, `AppData`, `Windows`, `.git`,
`.venv`, …) so a broad query cannot stall the agent.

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
| `open_url` | safe | `url*` (string) — `http(s)` URL or bare domain; anything else is rejected |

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
