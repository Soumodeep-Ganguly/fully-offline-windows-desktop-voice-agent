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
- `LLMResourceManager` keeps exactly one model resident at a time (unload before switching). Whisper/Ollama/Kokoro never run concurrently.
- LLM can only invoke tools registered in `ToolRegistry` (`tools/registry.py`) with schema-validated args. Shell tool is disabled by default (`tools.shell_enabled`). Don't bypass permissions/confirmation.
- Config: `config/defaults.json` is deep-merged under user's `%APPDATA%\LocalVoiceAgent\config.json`; models load by local path, never from the network at runtime.

## Testing notes

- Root `conftest.py` adds the project root to `sys.path`, so packages import as top-level (`from app.config import ...`) even when pytest runs from elsewhere.
- Ollama interactions are mocked in agent/client tests; no live server is ever needed.
