# LocalVoiceAgent

A fully **offline** Windows voice-command agent that runs entirely on CPU,
designed for a low-resource machine (Intel i7-8650U, 16 GB RAM, **no GPU**).

Speak a command → local Whisper transcribes it → a local Ollama agent decides
whether tools are needed and executes them → Kokoro speaks the reply. Nothing
ever leaves your computer.

---

## What it does

| Capability               | Implementation                                                                        |
| ------------------------ | ------------------------------------------------------------------------------------- |
| Speech-to-text           | **Whisper** via `faster-whisper` (CTranslate2, int8 CPU — far lighter than torch)     |
| Voice activity detection | **Silero VAD** (ONNX Runtime), ~800 ms silence = speech end                           |
| Text-to-speech           | **Kokoro** (ONNX, CPU) — Piper as an optional fallback                                |
| Agent LLM                | **Ollama** — local model (e.g. `qwen3.5:4b`) offline; auto-switches to a **cloud model** (e.g. `deepseek-v4-flash:cloud`) when online. Optional hosted providers: **OpenAI, Groq, OpenRouter, Google Gemini** |
| Tool calling             | Registered tools only — apps/windows, websites + browsers + YouTube playback, UI Automation (read/click controls), WhatsApp messages, VS Code typing, folders + file search, clipboard, notes, memory, timers, media keys, battery, screen lock, typing, time, system info (40 tools; see [TOOLS.md](TOOLS.md)) |
| Media & volume           | Voice control of play/pause, next/previous, stop, mute and volume (media key taps)    |
| Timers & reminders       | "set a timer for 5 minutes" — a tray balloon plus a spoken alert when it fires; persisted across restarts |
| Memory                   | **SQLite** (conversations, messages, memories, notes, timers, install history)          |
| UI                       | PySide6 floating always-on-top widget + system tray                                   |
| Character                | Procedural anime avatar with lip sync, blinking, cursor gaze and facial emotions      |
| Hotkeys                  | `CTRL+WINDOWS` push-to-talk, `CTRL+WINDOWS+SPACE` auto-stop, interrupt while speaking |
| Wake word (hands-free)   | Off by default; say "Hey <assistant name>" (e.g. "hey luna") to start listening — Whisper engine built in, openwakeword optional |
| Setup                    | Every-startup dependency + model detection with Yes/No install prompts                |

**Privacy:** microphone audio, transcripts, conversations, and the database
stay local. No telemetry, no analytics. During normal operation the only
network endpoint is the local Ollama server (`http://127.0.0.1:11434`); when
cloud models are enabled, requests route through it to Ollama's cloud, and
when a hosted provider is selected requests go only to that provider.

### Model providers

Settings → **LLM** → *Provider* switches between Ollama and any hosted
provider. Each provider has its own API key and model, so several can be
configured at once and swapped without retyping:

| Provider | Endpoint | Key |
| --- | --- | --- |
| Ollama | local server or Ollama Cloud | none (`ollama signin` for cloud) |
| OpenAI | `api.openai.com/v1` | platform.openai.com/api-keys |
| Groq | `api.groq.com/openai/v1` | console.groq.com/keys |
| OpenRouter | `openrouter.ai/api/v1` | openrouter.ai/keys |
| Google Gemini | `generativelanguage.googleapis.com/v1beta/openai` | aistudio.google.com/apikey |

**Load models** fetches that provider's live `/models` list (in a background
thread) and fills the model picker; the list is cached in settings so it is
still there after a restart. The model field is a **searchable dropdown**:
type any fragment (`flash`, `70b`) to filter the list case-insensitively, or
enter a model id by hand if it is not listed. Models you saved before are
listed first (the five most recent per provider, newest at the top), so going
back to a previous model is one click. The first-run wizard's
**online** page has the same searchable picker plus **Load models** and
**Test**: Test sends one tiny request to the chosen key + model (in a
background thread) and shows “OK” or the provider's own error in the wizard,
so a bad key is caught before the app ever starts.

**Test** verifies the key *and* the selected model before you save: it lists
models to authenticate, then sends a one-token chat to the chosen model, so a
typo, a bad key or an unavailable model is caught in Settings instead of
mid-conversation. For Ollama it checks reachability (and `ollama signin` for
`*:cloud` models) or whether the local model is installed.

**Failover:** if the active hosted provider fails *before producing any
text* (bad key, 404 model, rate limit, 5xx, DNS/connection error), the same
turn is retried on the next configured provider and a tray notification says
which one answered. The broken provider is skipped for the session (saving
Settings resets that), and a stream that already started is never restarted.
The **Fallback order** list on the same page sets which provider is tried
first (Up/Down); providers without an API key are skipped.

The active provider and model are shown on the LLM page (**Active now**) and
in the **tray tooltip** (`LocalVoiceAgent — Groq: llama-3.3-70b-versatile
(hosted)`), updated when you save settings or when the cloud model takes over.

**Provider errors** on the same page lists each provider's last failure with a
local timestamp, so a rejected key, missing model or rate limit is visible
without digging through logs. The ledger is written by runtime failover
(`FallbackClient`) as well as by **Test** and **Load models**, and it lives in
`llm.provider_errors.<id>` (message + time only — never keys or tracebacks).
Failures during a conversation also raise a tray notification.

Providers are OpenAI-compatible, so a new one is a `PROVIDERS` entry in
`ollama/providers.py` — no new client code. Keys are stored in
`%APPDATA%\LocalVoiceAgent\config\config.json`; logs never print them.

---

## Hardware profile

The app auto-detects CPU/RAM and applies the `LOW_RESOURCE_CPU` profile:

- sequential model residency — only one model is kept loaded at a time
  (`keep_alive` management + unload before switching);
- Whisper, Ollama, and Kokoro never run concurrently;
- conservative worker-thread limits;
- when available RAM is critically low the user is warned — nothing is ever
  terminated automatically.

---

## Install

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> `requirements.txt` intentionally avoids torch and CUDA packages. `torch` is
> only needed if you switch Kokoro to its torch backend or use openai-whisper.

### One-time model setup

Run the app once. The **Setup Check** runs on every startup and offers to
install missing pieces with explicit Yes/No prompts:

1. **Ollama** — download the installer, then run it, then pull the chosen
   local model (the offline fallback):
   ```
   ollama pull qwen3.5:4b
   ```
   (or answer YES in the app and it will pull it for you with progress).
   Cloud models need no install — when online the app uses them
   automatically.
2. **Whisper** — `Systran/faster-whisper-*` snapshot →
   `%LOCALAPPDATA%\LocalVoiceAgent\models\whisper-<size>` (loaded by path,
   never from the network).
3. **Silero VAD** — `silero_vad.onnx` → `%LOCALAPPDATA%\LocalVoiceAgent\models`.
4. **Kokoro** — `kokoro-v1.0.onnx` + `voices-v1.0.bin` → same folder
   (`pip install kokoro-onnx` for the engine).

All downloads are one-time and user-confirmed. After that the app works fully
offline.

### Offline installs

If you already have the wheel/model/installer files, use **Settings → install
from local files** by placing them in the expected directories — no Internet
required.

---

## Run

```bat
.venv\Scripts\python main.py            REM normal launch (quiet terminal)
.venv\Scripts\python main.py --background   REM start in the tray
.venv\Scripts\python main.py --show-logs    REM stream live logs to the terminal
```

Logs always go to `%APPDATA%\LocalVoiceAgent\logs\localvoiceagent.log`;
`--show-logs` also streams them to the terminal for testing/fixing.

### Hotkeys

| Hotkey                      | Action                                                   |
| --------------------------- | -------------------------------------------------------- |
| `CTRL + WINDOWS`            | Hold = listen (push-to-talk); release = transcribe & act |
| `CTRL + WINDOWS + SPACE`    | Listen until ~800 ms of silence (auto-stop)              |
| Voice hotkey while speaking | Immediately interrupts TTS and starts listening          |

The Win key is swallowed only while it is part of an active hotkey combo, so
the Start menu does not pop open during voice use.

### Hands-free wake word

Turn it on from the tray (**Wake Word (hands-free)**) or in **Settings → Wake
word** (enable, engine, threshold), then say the phrase — the assistant starts
listening, no hotkey needed. The phrase is always **“Hey” plus the assistant's
name** (by default “hey luna”): rename it on the General page, in the setup
wizard, or just by asking (“call yourself Max”), and the phrase follows. There
is no separate phrase to edit, so it can never go stale. Saving the dialog or
renaming re-arms the listener immediately, and the setting is persisted, so a
restart keeps hands-free mode on.

```json
"wakeword": {
  "enabled": false,
  "engine": "whisper",
  "sensitivity": 0.5,
  "threshold": 0.55,
  "cooldown_s": 3.0,
  "interrupt_while_speaking": true
}
```

- **`whisper` engine (default)** — needs nothing extra. An adaptive energy gate
  and the existing speech detector cut a short candidate clip whenever
  somebody speaks, and it is transcribed locally and matched against the
  phrase. One short Whisper run per utterance, so it is best in a quiet room.
- **`openwakeword` engine** — the low-power option: openwakeword's small ONNX
  keyword spotter scores every 80 ms (~1-2 % CPU, no Whisper).
  `pip install openwakeword`, and optionally drop your custom model at
  `%LOCALAPPDATA%\LocalVoiceAgent\models\wakeword\hey_luna.onnx`; without a
  custom file it uses the package's bundled models.

The listener holds the microphone only while the assistant is **idle**, and
while it is **speaking** when `interrupt_while_speaking` is on (default). That
second window is what makes **barge-in** work: say the phrase mid-reply and it
stops talking and starts listening. It is paused during capture, transcription
and thinking, so it never competes with the pipeline for the device.

> The mic can hear the speakers, so barge-in is most reliable with headphones
> or a headset mic. If replies are cutting themselves off (the assistant hears
> its own voice), set `interrupt_while_speaking` to `false`, raise
> `cooldown_s`, or use the `openwakeword` engine, which is much less prone to
> echo false-positives than a general transcriber.

Everything stays on the machine — no audio leaves the process.

### States

The floating widget is a small glowing circle whose color shows what the
assistant is doing right now:

| Color | State | Meaning |
| ----- | ----- | ------- |
| 🩶 Slate grey | `IDLE` | Waiting — nothing happening |
| 🔵 Blue | `LISTENING` | Microphone recording (hold `CTRL+WIN`, or auto-stop mode) |
| 🟡 Yellow | `TRANSCRIBING` | Converting your speech to text (Whisper) |
| 🟣 Purple | `THINKING` | The local LLM is working out the reply (spinning arc) |
| 🟠 Orange | `EXECUTING_TOOL` | Running a tool — opening an app, clipboard, notes, etc. |
| 🟢 Green | `SPEAKING` | Kokoro is speaking the reply aloud |
| 🔴 Red | `ERROR` | Something failed; recovers to grey automatically |

Typical voice cycle: `IDLE → LISTENING → TRANSCRIBING → THINKING →
[EXECUTING_TOOL → THINKING] → SPEAKING → IDLE`.

### Character

The avatar above the island is animated by `CharacterAnimator`
(`ui/character_widget.py`, Qt-free and unit-tested):

- **Lip sync** from the live TTS amplitude, with per-syllable mouth shaping
  and a head nod while speaking.
- **Body language per state** — head tilts while listening, looks up while
  thinking, leans back on error; hands ease between poses.
- **Eye contact** — the eyes follow the mouse cursor, blended with the state's
  gaze direction.
- **Blinking** every few seconds, occasionally twice in a row.
- **Emotions** picked from the reply text (`emotion_for_text`): happy, sad,
  surprised or curious change the mouth curve, brows, lids and blush, then
  fade back to neutral after ~7 s.

Character presets, size and Live2D engine are chosen in **Settings →
Character**.

Timers/reminders are stored in SQLite with a wall-clock due time, so they keep
counting while the app is closed; a reminder that came due while it was shut
down is announced on the next start.

What you'll usually see: **grey** while idle, **blue** while you hold the
keys and speak, a quick **yellow** flash while your words are transcribed,
then **purple** while the model thinks — on a CPU-only machine this is the
long stretch (it can last tens of seconds, since the LLM does all its work
locally). If a command needs a tool (e.g. "open notepad"), the circle
briefly turns **orange** between purple phases. When the reply is ready it
turns **green** while it's spoken, then back to **grey**. Any state can fall
to **red** (`ERROR`) and recover to grey.

---

## Model selection (local vs cloud)

Settings let you pick one **local model** (the offline fallback — at least one
is required) and one **cloud model**, both from dropdowns:

- **Local:** `qwen3.5:0.8b` / `2b` / `4b` / `9b` / `27b`, `gemma4:e2b` / `e4b` /
  `12b`, `nemotron-3-nano:4b`
- **Cloud:** `gemma4:cloud`, `gemma4:31b-cloud`, `deepseek-v4-flash:cloud`,
  `glm-5.2:cloud`, `glm-5.1:cloud`, `minimax-m2.7:cloud`, `minimax-m3:cloud`,
  `qwen3.5:cloud`, `qwen3.5:397b-cloud`, `nemotron-3-nano:30b-cloud`

At startup the app detects whether the machine is online: **online** (and
cloud models enabled) → the chosen cloud model is used; **offline** → the
chosen local model. `LLMResourceManager` keeps a single model resident at a
time.

### Voice latency (CPU)

A spoken turn is usually limited by the model, not by speech recognition or
speech synthesis. On a 4-core ultrabook CPU (`i7-8650U`, ~4.6 tok/s) the
defaults are tuned so a greeting answers in ~2 s of listening, ~7 s of
thinking and starts speaking ~8 s after you stop talking:

| `llm.` setting | Default | Why |
| --- | --- | --- |
| `thinking` | `false` | Reasoning models (Qwen3.5, Gemma 4) otherwise emit hundreds of hidden chain-of-thought tokens *before* the first word — minutes on CPU. Set `true` for deeper answers at the cost of that wait. |
| `tool_selection` | `auto` | Only the tool schemas the utterance could use are sent. All 40 together are ~2,500 prompt tokens, and Ollama re-reads the whole prompt whenever the user message changes (~19 s per turn). `all` sends every tool every time. |
| `max_reply_tokens` | `320` | Caps a rambling reply (and its spoken length); `0` removes the cap. |
| `keep_alive` | `30m` | How long the model stays loaded; a reload costs tens of seconds on first use. |
| `warm_on_start` | `true` | Loads the model in the background at startup so the first turn is not cold. |

The system prompt also asks for one or two short spoken sentences, because
every spoken word costs generation time and playback time. If you prefer
longer answers, raise `max_reply_tokens` and relax that rule first.

---

## Mobile client (LAN)

The desktop can serve a small LAN WebSocket bridge so a phone acts as a
remote: it shows the live state and transcripts, mirrors the mouth amplitude,
and can send text to the same agent (answered as text only — the desktop
stays quiet).

Enable it in **Settings → Mobile** — a switch, the port, and the pairing
token (with **Generate new**). The same keys live in
`%APPDATA%\LocalVoiceAgent\config.json`:

```json
"mobile": { "enabled": true, "port": 8765, "token": "", "voice_enabled": true }
```

Saving Settings restarts the bridge only when a mobile setting changed
(enabled, port, token, voice, agent name) — saving unrelated pages, like the
TTS voice, keeps connected phones online. With an empty token the app
generates one on first start, saves it back to the config and shows
`ws://<lan-ip>:8765?token=…` in a tray notification (and the log). Allow the
port on **private** networks when the Windows firewall asks.

**Pairing:** tray → **Pair Phone (QR Code)** shows the URL as a QR code (copy
button included); the same code is shown inline on **Settings → Mobile** and
updates as you edit the port or token. Scan it in the app and it connects
straight away — the token never has to be typed. `net/qr.py` is a
self-contained encoder (versions 1–10, byte mode) so this adds no dependency.

**Talking to it:** tap the phone's microphone button and speak — the app
streams 16 kHz PCM16 to the desktop, Whisper transcribes it there, and the
answer comes back as text (the desktop stays silent). While recording, the
phone shows a live mic level meter and an elapsed clock, and stops itself at
55 s (the desktop rejects anything over 60 s); `mobile.voice_enabled` turns
phone voice off without disabling the rest of the remote.

Phone questions and desktop voice share one agent, and turns are serialized:
if the desktop is mid-reply, a phone question waits for it instead of
interleaving tool calls or memory writes.

The Flutter client lives in `mobile/` with its Android project checked in —
see `mobile/README.md` for the `flutter build apk --debug` step and the full
message protocol. It remembers the last
address it connected to, so a relaunch only needs one tap. It is a scaffold:
the Dart sources are checked in but were not built here (no Flutter SDK on
this machine).

---

## Project layout

```
main.py                     entry point
app/                        application, state machine, events, config, resources
setup/                      dependency checks + Yes/No installer + model manager
audio/                      microphone, speaker, capture/VAD orchestration
stt/                        Whisper engine + model info
vad/                        Silero VAD + pure speech-activity state machine
tts/                        Kokoro / Piper engines + TTS manager (interruption)
ollama/                     HTTP client, agent runtime, model router, LLM resources
tools/                      registry, permissions, windows, desktop, clipboard,
                            browser, notes, system, timers, shell (disabled)
TOOLS.md                    every tool, its arguments and permission level
memory/                     SQLite (per-thread connections, WAL) + memory manager
ui/                         floating widget, tray, settings, history, wizard
hotkeys/                    global hotkeys (pynput, Start-menu suppression)
wakeword/                   phrase matching + gating, Whisper/openwakeword engines, listener
net/                        LAN WebSocket bridge (chat, voice), QR pairing encoder
mobile/                     Flutter phone client + Android project (see mobile/README.md)
response/                   speech-friendly response processing
utils/                      logging (redacted), platform paths, CPU/RAM detection
tests/                      unit tests — no hardware or network required
config/defaults.json        LOW_RESOURCE_CPU profile defaults
build_windows.bat           PyInstaller packaging
```

Data lives in `%APPDATA%\LocalVoiceAgent` (config, DB, logs) and
`%LOCALAPPDATA%\LocalVoiceAgent` (models, cache) — nothing next to the exe.

---

## Security

- The LLM can only call explicitly registered tools with schema-validated
  arguments; it can **never** execute arbitrary Python.
- The shell tool is **disabled by default** and, when enabled, requires
  confirmation every time, has a blocklist of destructive commands, a
  timeout, and captured output.
- Tool results are never spoken as JSON; the response processor speaks
  short, conversational confirmations.
- Logging redacts secrets and never logs audio or clipboard content. The
  local log file records pipeline stages for debugging — your request
  (`[USER]`), model reply (`[MODEL RESPONSE]`), tool calls and TTS — and
  `--show-logs` streams them to the terminal. Debug audio recordings stay
  opt-in.

---

## Tests

```bat
.venv\Scripts\pip install pytest requests
.venv\Scripts\python -m pytest tests -q
```

The suite covers the state machine, config, SQLite memory (including
multi-threaded writes), response processing, model routing, LLM resource
management, VAD state transitions, tool validation/permissions, the agent
tool loop (mocked Ollama), dependency checks, and hotkey combos — with no
hardware, network, or model files required.

---

## Packaging

```bat
build_windows.bat
```

Produces `dist\LocalVoiceAgent\LocalVoiceAgent.exe` (one-dir). AI models are
**not** bundled — they live in `%LOCALAPPDATA%\LocalVoiceAgent\models`.
