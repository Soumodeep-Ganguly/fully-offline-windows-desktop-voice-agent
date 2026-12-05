# AGENTS.md

LocalVoiceAgent: fully offline, Windows-only, CPU-only voice agent (PySide6 UI). Target hardware is a 16 GB RAM laptop with no GPU — every change must respect that budget.

## Commands

```bat
REM Tests (fast, ~4 s, no hardware/network/model files required)
.venv\Scripts\python -m pytest tests -q

REM Single file
.venv\Scripts\python -m pytest tests\test_config.py -q

REM Run the app (opens Qt widget, grabs global hotkeys and mic — do not launch casually)
.venv\Scripts\python main.py --show-logs

REM Package (requires: .venv\Scripts\pip install pyinstaller — NOT in requirements.txt)
build_windows.bat
```

There is no lint/typecheck config in this repo — don't invent one.

## Hard constraints

- **Never add torch or CUDA dependencies.** The stack deliberately avoids them: faster-whisper (CTranslate2 int8) instead of openai-whisper, Silero VAD and Kokoro via ONNX Runtime. `kokoro-onnx` and `piper-tts` are also absent from `requirements.txt`.
- Heavy/optional deps (`kokoro_onnx`, `piper`) are imported lazily *inside methods*, so imports never fail and tests run without them. Keep this pattern when adding engine backends.
- Windows-only code throughout (pywin32, pynput win32 backends); paths use `%APPDATA%\LocalVoiceAgent` (config, DB, logs) and `%LOCALAPPDATA%\LocalVoiceAgent\models`. Nothing is stored next to the source or exe.

## Architecture

Entry point `main.py` → `VoiceAgentApplication` (`app/application.py`), which wires everything:

- Pipeline is driven by `EventBus` (`app/events.py`) + `StateMachine` (`app/state_machine.py`): `IDLE → LISTENING → TRANSCRIBING → THINKING → [EXECUTING_TOOL] → SPEAKING`.
- STT/VAD/TTS/audio managers are created as `None` and lazy-loaded on first use — don't assume they exist at startup.
- `AgentRuntime.run` serialises turns (`_run_lock`): the desktop pipeline, phone chat and phone voice each call it from their own thread, so a second question queues instead of interleaving tool calls and memory writes. Call `run()` (never `_run_turn`), and don't hold other locks across it.
- `LLMResourceManager` keeps exactly one model resident at a time (unload before switching). Whisper/Ollama/Kokoro never run concurrently.
- Providers: `ollama/providers.py` holds `PROVIDERS` (Ollama + OpenAI-compatible hosted APIs: OpenAI, Groq, OpenRouter, Gemini). `OpenAICompatClient` translates OpenAI SSE/tool-call deltas into Ollama-shaped chunks so `AgentRuntime` stays provider-agnostic; `build_client()`/`create_client()` pick the client. Adding a provider is one dict entry (`base_url`, `key_url`, `models`) — no new client. Keys live per provider in `llm.api_keys.<id>` (`settings.api_key()` / `set_api_key()`), never log them and never send them anywhere but that provider's `base_url`. Tool results must reference the assistant `tool_calls[].id` (`_encode_messages` mints `call_<name>` ids), not the tool name. `fetch_models()` and `check_provider()` are network calls — run them off the UI thread (the Settings dialog uses daemon threads + queued Qt signals) and cache fetched ids in `llm.provider_models.<id>`. `check_provider()` authenticates via `/models` then does a one-token chat to prove the model exists. `FallbackClient` wraps the built client: a provider that fails before emitting text is skipped for the session and the next provider in `llm.fallback_order` (Settings → LLM list, `Settings.fallback_order` appends any unlisted hosted provider) that has a key answers the turn via `on_fallback`; never restart a stream that already produced output, and never persist a failover to settings. Failures are persisted per provider via `Settings.record_provider_error()` → `llm.provider_errors.<id>` (`{message, at}`) and shown in Settings → LLM → Provider errors; `FallbackClient` records every `OllamaError` it sees and the dialog records Test/Load-models failures. Keep the message flat/truncated and free of keys or tracebacks. The active provider/model is surfaced by `Settings.provider_label` / `active_model_label()` — used by the Settings **Active now** row and the tray tooltip (`_update_tray_tooltip`, refresh it whenever the effective model changes). `_apply_settings_changes` rebuilds the client, which resets the skip list.
- LLM can only invoke tools registered in `ToolRegistry` (`tools/registry.py`) with schema-validated args. Shell tool is disabled by default (`tools.shell_enabled`). Don't bypass permissions/confirmation: `tools/permissions.py` defines `SAFE`/`CONFIRM`/`ASK`, and anything that destroys data or disrupts the user (closing apps, deleting notes, locking the screen, shell) is `CONFIRM`/`ASK`. `TOOLS.md` is the authoritative list — update it whenever a tool is added, renamed or re-levelled, and keep new tools' filesystem work bounded (see `tools/desktop.py:search_files`) and lazily imported so tests run without hardware.
- `tools/media.py` taps Windows media/volume keys via the shared `_send_key` helper. `tools/timers.py` owns `TimerService` (thread-safe, clock-injectable); the application exposes it on `ToolContext.timers`, polls `pop_due()` from a 1 s QTimer, and speaks due timers through `_speak_notice` (borrows THINKING→SPEAKING only when idle, so a notice never hijacks a session).
- Timers persist via `TimerService(store=MemoryManager)`: the `timers` table holds wall-clock epoch due times (the monotonic clock resets per process), and `_build_tools` calls `restore()` once at startup. Store failures are swallowed on purpose — timers must still work with a broken DB.
- Wake word lives in `wakeword/`: `detector.py` (phrase matching + cooldowns, pure), `engines.py` (default `WhisperWakeEngine` reuses the local Whisper model on short candidate clips; `OpenWakeWordEngine` is an optional lazy import) and `listener.py` (one background thread, `Microphone` injected). `_sync_wake_word_state` runs the listener in `IDLE` and in `SPEAKING` (barge-in, `wakeword.interrupt_while_speaking`, default on) and pauses it everywhere else; pausing closes the mic stream so the pipeline always owns the device. `_on_wake_ui` is the single entry point for both cases — it pauses the listener, calls `_interrupt_speech()` and starts an auto-stop session (SPEAKING→LISTENING is a legal transition). While speaking, the mic can also hear the TTS, which is the known echo caveat; don't add hidden heuristics for it — the setting and cooldown are the supported knobs. `_stt_lock` serialises Whisper between the pipeline and the wake transcriber. Off by default (`wakeword.enabled`), toggled from the tray or the Settings dialog's "Wake word" page (enable/phrase/engine/threshold). `_apply_settings_changes` calls `_apply_wake_word_settings`, which re-arms the listener so edited values take effect without a restart; unexposed keys (sensitivity, cooldown, barge-in) must survive the dialog's save because `Settings.update` deep-merges.
- Mobile/LAN: `net/ws_server.py` is a **stdlib-only** RFC 6455 text-frame server (`asyncio` in one daemon thread; `broadcast()` is thread-safe via `call_soon_threadsafe`). Keep it dependency-free — do not swap in `websockets`/aiohttp. Protocol v1: server→`hello`/`state`/`transcript`/`amplitude`/`reply`/`error`/`ack`/`pong`, client→`chat`/`ping`; auth is `?token=` compared with `hmac.compare_digest`, and the token is generated once into `mobile.token`. `_on_mobile_chat` runs on the bridge loop, so it only spawns a thread (`_run_mobile_chat`) — never call the agent inline there. Phone chat and voice answers are text only and do not speak. Amplitude is throttled to 20/s (`_mobile_amplitude_at`) because the TTS callback fires at speaker rate. Phone voice: client sends `audio_begin` → binary PCM16 LE frames → `audio_end`; the bridge keeps a per-client buffer (`MAX_AUDIO_BYTES` = 60 s at 16 kHz mono, `MIN_AUDIO_SECONDS` = 0.2), emits `voice` status events (`received`/`transcribing`/`done`) and calls `on_audio(pcm, rate, channels)` once per utterance. `_on_mobile_audio` runs on the bridge loop and only spawns a thread; `_run_mobile_audio` converts PCM (`_pcm_to_float`, mono/stereo) and reuses the shared Whisper lock, then `_answer_mobile` (also used by `_run_mobile_chat`). Off switch: `mobile.voice_enabled`; `hello.features` advertises `voice` only when it is on. Off by default (`mobile.enabled`); `_apply_settings_changes` → `_apply_mobile_settings` restarts the bridge **only** when `_mobile_signature()` (enabled/host/port/token/voice_enabled/agent name) changed, so saving unrelated settings keeps phones connected. `ui/settings.py` exposes the bridge on the **Mobile** page (enable, `mobile.port`, `mobile.token` + Generate new, plus an inline pairing QR) — keep `host`/`voice_enabled` unexposed but preserved (Settings deep-merges). The QR preview (`_refresh_mobile_qr`) is built from the *current* field values with `lan_ip()`/`mobile.host`, so it does not need the running bridge; with an empty token it shows a "save first" hint instead. The Flutter client in `mobile/` is **not** covered by `pytest` and its SDK is not a project dependency; when you touch its Dart, check it with `flutter analyze` and `flutter build apk --debug` (Flutter 3.50.2 / Dart 3.14, Android project checked in under `mobile/android/`) and keep it in sync with `mobile/README.md`'s protocol. Release builds are signed from `mobile/android/key.properties` (gitignored, same as the keystore `android/app/luna-release.jks`); never commit either, and never replace an existing keystore — the certificate fingerprint is what lets an installed app be updated. Icon and splash PNGs are generated by `mobile/tool/generate_icons.py`, so edit that script and rerun it instead of touching `res/` by hand. Its mic uses `record` 7.x (`AudioEncoder.pcm16bits`, 16 kHz mono) and streams chunks through `LanClient.sendAudioChunk`. `BridgeStore` (`pairing.dart`) persists the last host/port/token with `shared_preferences` (`SharedPreferencesAsync`) and `ConnectScreen` pre-fills from it on launch.

- Phone pairing: `ui/pair_dialog.py` renders the bridge URL as a QR code (`net/qr.py`), opened from tray → **Pair Phone (QR Code)** (`_open_pair_dialog`). `net/qr.py` is a **stdlib-only** byte-mode QR encoder (versions 1–10, all ECC levels, mask selection, format/version bits); do not replace it with the `qrcode`/Pillow packages. The QR is always black on white (inverted codes fail on many scanners) and includes the token, so keep the URL out of logs/screenshots. Dart side: `mobile/lib/pairing.dart` parses `ws://host:port?token=…`, `mobile/lib/scan_screen.dart` wraps `mobile_scanner` (7.x, needs Dart ≥3.7 + camera permission).
- Config: `config/defaults.json` is deep-merged under user's `%APPDATA%\LocalVoiceAgent\config.json`; models load by local path, never from the network at runtime.

## UI layer (`ui/`)

- `FloatingWidget` is the floating island (82x24, frameless translucent `Qt.Tool`). Hover reveals gear (Settings) and X (quit) buttons; double-click emits `auto_listen_requested` → continuous auto-stop listening. Drag emits `position_changed`; hover survives spurious leave events via a 250 ms grace re-check against `QCursor.pos`.
- `CharacterWidget` (`ui/character_widget.py`) is a decorative chibi character window above the island. **It sets `WA_TransparentForMouseEvents` — never remove this**, or it steals hover/clicks from the island. `CharacterAnimator` is pure logic (Qt-free) so it stays unit-testable; hand poses ease toward per-state targets, head tilt/nod and gaze ease every tick, and `set_emotion()` fades back to neutral after ~7 s (the app feeds it `emotion_for_text()` per spoken sentence on the UI thread).
- The head is painted as one group (`_paint_head`) rotated around the neck. When adding outline passes, call `setBrush(NoBrush)` first — `QPainter.drawPath()` fills with the *current* brush, which once flooded the face with a translucent dress tint.
- Settings dialog uses a sidebar (`QListWidget#settingsSidebar` + `QStackedWidget`), not tabs.
- Cross-thread UI updates go through `_UiBridge` queued signals (`app/application.py`) — bus handlers run on the publisher's thread.

## TTS / lip sync

- `Speaker` writes playback in 100 ms chunks and emits per-chunk RMS via `on_amplitude` → `TTSManager.on_amplitude` → `TOPIC_TTS_AMPLITUDE` on the bus → `_UiBridge.amplitudeChanged` → character mouth.
- `TTSManager._pending` counts accepted-but-not-played sentences; `is_busy()` = pending or speaker playing. The pipeline thread (`_process_utterance`) stays in SPEAKING until `is_busy()` drains — don't shortcut it to IDLE when `agent.run()` returns.

## Internet / cloud detection

- `utils/system.has_internet()` probes multiple endpoints with retries (single-host single-attempt checks caused false "offline" at startup).
- If cloud models are enabled but startup detection fails, a daemon thread (`net-recheck`, stopped by `_exit`) re-probes every 2 s for ~60 s and switches to the cloud model live via `_on_online_ui`.

## VAD / auto-stop

- If the Silero model is missing or inference fails repeatedly (25 frames), `AudioManager` fails over to `EnergyVoiceGate` (`vad/base.py`) — an adaptive-RMS gate fed into the same `SpeechActivityDetector` timing machine. Never leave auto_stop mode without a working detector: it would listen until the 60 s max duration.
- `EnergyVoiceGate` classifies via threshold + envelope statistics: only STATIONARY windows (low CV *and* small max-min spread) may move the noise floor — speech never raises it, so long replies can't make it go deaf. A 1.5 s grace in `_auto_stop_utterance` suppresses calibration-time false ends.
- `SpeechActivityDetector.feed` advances its own virtual clock (`frame_duration_s` per call); pass explicit timestamps only in tests.

## Testing notes

- Root `conftest.py` adds the project root to `sys.path`, so packages import as top-level (`from app.config import ...`) even when pytest runs from elsewhere.
- Ollama interactions are mocked in agent/client tests; no live server is ever needed.
