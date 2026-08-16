"""VoiceAgentApplication — the QApplication that wires everything together.

Startup order:
1. logging + directories + settings + SQLite memory
2. Ollama client + dependency checks (every startup)
3. Setup check dialog + per-dependency Yes/No installs
4. first-run wizard (first launch only)
5. tray + floating widget + hotkeys + pipeline + resource monitor
"""

from __future__ import annotations

import sys
import threading

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from app.events import (
    EventBus, TOPIC_AGENT_STATUS, TOPIC_ERROR, TOPIC_STATE, TOPIC_TRANSCRIPT,
    TOPIC_TTS_STARTED, TOPIC_TTS_STOPPED,
)
from app.resource_manager import AppResourceManager
from app.state_machine import (
    EXECUTING_TOOL, IDLE, LISTENING, SPEAKING, StateMachine, THINKING,
    TRANSCRIBING, ERROR,
)
from audio.manager import AudioManager
from audio.microphone import Microphone
from audio.speaker import Speaker
from hotkeys.manager import HotkeyManager
from memory.database import Database
from memory.manager import MemoryManager
from ollama.agent import AgentRuntime
from ollama.client import OllamaClient
from ollama.model_router import ModelRouter
from ollama.resource_manager import LLMResourceManager
from response.processor import ResponseProcessor
from setup.dependency_manager import DependencyManager
from setup.dependency_checks import missing_statuses, DependencyStatus
from tools.permissions import PermissionLevel
from tools.registry import ToolContext, ToolRegistry
from ui.floating_widget import FloatingWidget
from ui.history import HistoryDialog
from ui.settings import SettingsDialog
from ui.setup_wizard import FirstRunWizard, ProgressDialog, SetupCheckDialog, YesNoDialog
from ui.styles import APP_QSS
from ui.system_tray import SystemTray
from utils.logging import get_logger, setup_logging
from utils.platform import ensure_directories, is_windows
from utils.system import ResourceMonitor

log = get_logger("application")


class _UiBridge(QObject):
    """Marshals cross-thread UI updates (state changes, warnings) onto the
    Qt thread via queued signals."""

    stateChanged = Signal(str)
    warning = Signal(str, str)

    def __init__(self, app, parent=None) -> None:
        super().__init__(parent)
        self.stateChanged.connect(app._on_state_ui, Qt.ConnectionType.QueuedConnection)
        self.warning.connect(app._on_warning_ui, Qt.ConnectionType.QueuedConnection)


class _FailBridge(QObject):
    """Marshal worker-thread failures onto the UI thread (QTimer is not
    safe to touch from a non-Qt thread)."""

    failed = Signal(str, str)

    def __init__(self, app, parent=None) -> None:
        super().__init__(parent)
        self.failed.connect(app._on_fail_ui, Qt.ConnectionType.QueuedConnection)


class _ConfirmationBridge(QObject):
    """Marshals tool confirmations from worker threads to the UI thread."""

    request = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._approved = False
        self.request.connect(self._handle, Qt.ConnectionType.BlockingQueuedConnection)

    def confirm(self, prompt: str) -> bool:
        self._approved = False
        self.request.emit(prompt)
        return self._approved

    @Slot(str)
    def _handle(self, prompt: str) -> None:
        dlg = YesNoDialog("Tool confirmation", prompt, "", optional=False)
        dlg.exec()
        self._approved = dlg.result_yes


class VoiceAgentApplication(QApplication):
    def __init__(self, argv, background: bool = False, show_logs: bool = False) -> None:
        super().__init__(argv)
        self.setApplicationName("LocalVoiceAgent")
        self.background = background
        self.show_logs = show_logs
        self._shutting_down = False

        self.dirs = ensure_directories()
        setup_logging(self.dirs["logs"], console=show_logs)
        self.setStyleSheet(APP_QSS)

        from app.config import Settings

        self.settings = Settings()
        self.bus = EventBus()
        self.state = StateMachine(self.bus)
        self.state.add_listener(self._on_state_changed)

        self.db = Database(self.dirs["data"] / "localvoiceagent.db")
        self.memory = MemoryManager(self.db)

        self.client = OllamaClient(self.settings.llm_host)
        self.router = ModelRouter(
            self.settings.agent_model, self.settings.reasoning_model,
            self.settings.routing_mode,
        )
        self.llm_resources = LLMResourceManager(
            self.client, self.settings.agent_model, self.settings.reasoning_model,
            self.settings.get("llm.keep_alive", "10m"), bus=self.bus,
        )
        self.app_resources = AppResourceManager(self.llm_resources, self.bus,
                                                self.settings.get("performance.resource_poll_interval_s", 5))

        self.processor = ResponseProcessor()

        # Bridges must exist before tools are built — ToolRegistry binds
        # tool_context.confirm to confirm_bridge.confirm.
        self.confirm_bridge = _ConfirmationBridge(self)
        self.fail_bridge = _FailBridge(self)
        self.ui_bridge = _UiBridge(self)

        self._build_tools()
        self._build_agent()

        # Engines (lazy — loaded on first use).
        self.stt = None
        self.vad = None
        self.tts_manager = None
        self.audio_manager: AudioManager | None = None

        # UI.
        self.tray = None
        self.widget = None
        self._voice_enabled = True
        self._pipeline_thread: threading.Thread | None = None

        self.dependency_manager = DependencyManager(
            settings=self.settings, client=self.client, memory=self.memory,
            models_dir=self.dirs["models"],
        )
        self.dependency_manager.prompt_yes_no = self._prompt_dependency
        self.dependency_manager.show_progress = self._run_progress

        # Hotkeys.
        self.hotkeys = HotkeyManager(
            push_to_talk=tuple(self.settings.get("hotkeys.push_to_talk", ["ctrl", "win"])),
            auto_stop=tuple(self.settings.get("hotkeys.auto_stop", ["ctrl", "win", "space"])),
        )
        self.hotkeys.on_ptt_press = self._on_ptt_press
        self.hotkeys.on_ptt_release = self._on_ptt_release
        self.hotkeys.on_auto_stop = self._on_auto_stop

        # Wire UI after engines are ready.
        QTimer.singleShot(0, self._startup)

    # ------------------------------------------------------------- pipeline

    def _build_tools(self) -> None:
        self.tool_context = ToolContext()
        self.tool_context.settings = self.settings
        self.tool_context.memory = self.memory
        self.tool_context.confirm = self.confirm_bridge.confirm
        self.tool_context.log = lambda m: log.info("%s", m)

        self.registry = ToolRegistry(self.tool_context)
        from tools import browser, clipboard, notes, shell, system, windows

        self.registry.register_many(windows.build_tools())
        self.registry.register_many(clipboard.build_tools())
        self.registry.register_many(browser.build_tools())
        self.registry.register_many(notes.build_tools())
        self.registry.register_many(system.build_tools())
        self.registry.register_many(shell.build_tools(enabled=bool(self.settings.get("tools.shell_enabled", False))))

    def _build_agent(self) -> None:
        self.agent = AgentRuntime(
            client=self.client,
            router=self.router,
            resources=self.llm_resources,
            registry=self.registry,
            processor=self.processor,
            memory=self.memory,
            bus=self.bus,
            settings=self.settings,
        )

    def _build_audio(self) -> None:
        """Lazily create audio engines (dependency-aware)."""
        if self.audio_manager is not None:
            return
        from stt.whisper_engine import WhisperEngine
        from vad.silero import SileroVAD, default_model_path

        mic = Microphone(sample_rate=int(self.settings.get("voice_input.sample_rate", 16000)),
                         device=self.settings.get("voice_input.microphone"))
        speaker = Speaker(device=self.settings.get("voice_output.speaker"))

        self.stt = WhisperEngine(
            model=self.settings.whisper_model,
            language=self.settings.get("voice_input.language", "en"),
            cpu_threads=int(self.settings.get("voice_input.cpu_threads", 0) or 0),
            models_dir=self.dirs["models"],
        )
        self.vad = SileroVAD(default_model_path(self.dirs["models"]))

        from tts.base import TTSManager
        from tts.kokoro import KokoroEngine
        from tts.piper import PiperEngine

        if self.settings.tts_engine == "piper":
            engine = PiperEngine()
        else:
            engine = KokoroEngine(
                voice=self.settings.get("voice_output.kokoro_voice", "af_heart"),
                model_path=self.dirs["models"] / "kokoro-v1.0.onnx",
                voices_path=self.dirs["models"] / "voices-v1.0.bin",
            )
        self.tts_manager = TTSManager(engine, speaker)
        self.tts_manager.on_state = lambda playing: (
            self.bus.publish(TOPIC_TTS_STARTED if playing else TOPIC_TTS_STOPPED)
        )

        self.audio_manager = AudioManager(
            microphone=mic,
            vad=self.vad,
            settings=self.settings,
            debug_recording=bool(self.settings.get("debug.save_recordings", False)),
            recordings_dir=self.dirs["recordings"],
        )
        self.audio_manager.on_utterance = self._on_utterance
        self.audio_manager.on_speech_state = self._on_speech_state
        self.audio_manager.on_error = lambda msg: self._fail("audio", msg)

    # --------------------------------------------------------------- startup

    def _startup(self) -> None:
        try:
            statuses = self.dependency_manager.check_all()
            self._run_setup(statuses)
            if self._shutting_down:
                return
            self._start_services()
            self._finish_startup()
        except Exception:  # noqa: BLE001
            log.exception("startup failed")
            self.quit()

    def _run_setup(self, statuses: list[DependencyStatus]) -> None:
        dialog = SetupCheckDialog(statuses)
        missing = missing_statuses(statuses)
        if missing:
            choice = dialog.exec()
            if choice == 0:
                # Skipped by user — disable voice mode with an explanation.
                self._voice_enabled = False
                self._notify("Setup skipped",
                             "Some features are unavailable until dependencies are installed.")
                return
        resolved = self.dependency_manager.resolve(statuses)
        if not resolved:
            self._voice_enabled = False

        # First run wizard.
        if not self.settings.get("setup.first_run_done", False):
            services = type("WizardServices", (), {
                "test_mic": self._test_mic,
                "test_stt": self._test_stt,
                "test_tts": self._test_tts,
            })()
            wizard = FirstRunWizard(services)
            wizard.exec()
            self.settings.set("setup.first_run_done", True)
            self.settings.save()

    def _start_services(self) -> None:
        self._build_audio()
        self.tray = SystemTray(self._app_icon())
        self.tray.show()
        self._connect_tray()

        if self.settings.get("general.show_floating_widget", True):
            self.widget = FloatingWidget(self.settings)
            if not self.background:
                self.widget.show()

        self.hotkeys.start()
        self.app_resources.start()
        self.app_resources.on_warning = self._on_warning_from_worker

        # Default TTS state so the widget reflects the initial condition.
        self.widget.set_state(self.state.state) if self.widget else None
        self.bus.publish(TOPIC_STATE, self.state.state)

    def _finish_startup(self) -> None:
        log.info("LocalVoiceAgent started (voice %s)", "on" if self._voice_enabled else "off")

    def _app_icon(self) -> QIcon:
        # A simple generated icon (no external asset required).
        from PySide6.QtGui import QColor, QPixmap

        pixmap = QPixmap(64, 64)
        pixmap.fill(Qt.GlobalColor.transparent)
        from PySide6.QtGui import QPainter

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#3b82f6"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(4, 4, 56, 56)
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(24, 24, 16, 16)
        painter.end()
        return QIcon(pixmap)

    # ------------------------------------------------------------------ tray

    def _connect_tray(self) -> None:
        t = self.tray
        t.act_show_hide.triggered.connect(self._toggle_widget)
        t.act_settings.triggered.connect(self._open_settings)
        t.act_history.triggered.connect(self._open_history)
        t.act_enable_voice.triggered.connect(self._enable_voice)
        t.act_disable_voice.triggered.connect(self._disable_voice)
        t.act_reload_models.triggered.connect(self._reload_models)
        t.act_restart.triggered.connect(self._restart_agent)
        t.act_exit.triggered.connect(self._exit)
        t.tray.activated_callback = self._toggle_widget
        t.tray.showMessage("LocalVoiceAgent",
                           "Ready. Hold CTRL+WINDOWS and speak, or press "
                           "CTRL+WINDOWS+SPACE for auto-stop.",
                           QIcon(), 4000)

    def _toggle_widget(self) -> None:
        if self.widget:
            self.widget.setVisible(not self.widget.isVisible())

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self.dependency_manager, None)
        dialog.exec()
        # Apply live changes.
        self.router.set_mode(self.settings.get("llm.routing", "auto"))
        self.llm_resources.agent_model = self.settings.agent_model
        self.llm_resources.reasoning_model = self.settings.reasoning_model
        self.llm_resources.client = OllamaClient(self.settings.llm_host)
        self.hotkeys.reset_keys()

    def _open_history(self) -> None:
        HistoryDialog(self.memory).exec()

    def _enable_voice(self) -> None:
        self._voice_enabled = True
        self.tray.act_enable_voice.setChecked(True)

    def _disable_voice(self) -> None:
        self._voice_enabled = False
        self.tray.act_enable_voice.setChecked(False)
        self._stop_current_flow()

    def _reload_models(self) -> None:
        self.llm_resources.shutdown()
        if self.stt is not None:
            self.stt.unload()
        if self.tts_manager is not None:
            self.tts_manager.shutdown()
        self.tray.show_message("Models", "Models unloaded. They will reload on next use.")

    def _restart_agent(self) -> None:
        self._stop_current_flow()
        self.llm_resources.shutdown()
        if self.stt is not None:
            self.stt.unload()
        self.state.reset()
        self.tray.show_message("Agent", "Agent restarted.")

    def _exit(self) -> None:
        self._shutting_down = True
        self.hotkeys.stop()
        self.app_resources.stop()
        self._stop_current_flow()
        if self.tts_manager is not None:
            self.tts_manager.shutdown()
        self.llm_resources.shutdown()
        self.db.close_all()
        self.quit()

    def _notify(self, title: str, message: str) -> None:
        """Show a tray balloon when the tray exists; otherwise log. The tray
        is created after the setup phase, so setup/wizard code paths (e.g.
        the STT/TTS tests) must not assume it exists yet."""
        if self.tray is not None:
            self.tray.show_message(title, message)
        else:
            log.info("%s: %s", title, message)

    def _on_warning_from_worker(self, title: str, message: str) -> None:
        self.ui_bridge.warning.emit(title, message)

    def _on_warning_ui(self, title: str, message: str) -> None:
        if self.tray:
            self.tray.show_message(title, message)

    # ------------------------------------------------------------- hotkeys

    def _on_ptt_press(self) -> None:
        if not self._voice_enabled:
            return
        self._interrupt_speech()
        self._start_listening("push_to_talk")

    def _on_ptt_release(self) -> None:
        if self.audio_manager and self.state.is_in(LISTENING):
            # In auto-stop mode the VAD owns the ending — releasing the
            # keys must not cut the user off mid-sentence.
            if self.audio_manager.mode != "auto_stop":
                self.audio_manager.stop_listening()

    def _on_auto_stop(self) -> None:
        if not self._voice_enabled:
            return
        self._interrupt_speech()
        self._start_listening("auto_stop")

    def _interrupt_speech(self) -> None:
        if self.tts_manager is not None and self.tts_manager.is_speaking():
            self.tts_manager.stop()
            self.bus.publish(TOPIC_TTS_STOPPED)

    def _start_listening(self, mode: str) -> None:
        if self.audio_manager is None:
            self._build_audio()
        try:
            if self.state.is_in(LISTENING):
                # CTRL+WIN+SPACE fires the PTT press (CTRL+WIN) first and
                # the auto-stop trigger (SPACE) second — upgrade the running
                # session instead of erroring on a duplicate transition.
                self.audio_manager.ensure_mode(mode)
                return
            self.state.transition(LISTENING)
            self.audio_manager.start_listening(mode)
        except Exception:  # noqa: BLE001
            log.exception("failed to start listening")
            self._fail("listening", "Could not start the microphone")

    def _stop_current_flow(self) -> None:
        if self.audio_manager is not None:
            self.audio_manager.cancel()
        if self.tts_manager is not None:
            self.tts_manager.stop()
        self.state.reset()

    # ------------------------------------------------------------- pipeline

    def _on_speech_state(self, speaking: bool) -> None:
        # Only the listening indicator changes; state machine stays LISTENING.
        pass

    def _on_utterance(self, audio, sample_rate: int) -> None:
        if self._voice_enabled is False:
            return
        self._pipeline_thread = threading.Thread(
            target=self._process_utterance, args=(audio, sample_rate),
            name="pipeline", daemon=True,
        )
        self._pipeline_thread.start()

    def _process_utterance(self, audio, sample_rate: int) -> None:
        try:
            self._set_state(TRANSCRIBING)
            if self.stt is None:
                raise RuntimeError("STT not available")
            self.stt.load()
            transcript = self.stt.transcribe(audio, sample_rate)
            self.bus.publish(TOPIC_TRANSCRIPT, {"final": True, "text": transcript})
            log.info("[USER] %s", transcript)
            if not transcript.strip():
                self._set_state(IDLE)
                return
            self._set_state(THINKING)
            self.memory.add_message("user", transcript)

            def on_sentence(sentence: str) -> None:
                if self.tts_manager is not None and self.state.is_in(THINKING, SPEAKING):
                    self._set_state(SPEAKING)
                    log.info("[KOKORO SPEAKING] %s", sentence)
                    self.tts_manager.speak(sentence)

            final = self.agent.run(transcript, on_sentence=on_sentence)
            self.memory.add_message("assistant", final)
            # Flush any buffered tail already handled by agent.run.
            self._set_state(IDLE)
        except Exception as exc:  # noqa: BLE001
            log.exception("pipeline failed")
            self._fail("pipeline", str(exc))

    def _set_state(self, state: str) -> None:
        try:
            self.state.transition(state)
        except Exception:
            # Transitions from an unexpected state should still settle safely.
            try:
                self.state.reset()
                self.state.transition(state)
            except Exception:
                pass

    def _on_state_changed(self, _old: str, new: str) -> None:
        # Called on the publishing thread (worker) — marshal to the UI thread.
        self.ui_bridge.stateChanged.emit(new)

    def _on_state_ui(self, new: str) -> None:
        if self.widget:
            self.widget.set_state(new)
        if new == SPEAKING:
            self.bus.publish(TOPIC_TTS_STARTED)

    # -------------------------------------------------------------- testing

    def _test_mic(self) -> None:
        self._start_listening("auto_stop")
        QTimer.singleShot(3000, self._stop_test_mic)

    def _stop_test_mic(self) -> None:
        if self.audio_manager:
            self.audio_manager.stop_listening()

    def _test_stt(self) -> None:
        QTimer.singleShot(2000, self._run_stt_test)

    def _run_stt_test(self) -> None:
        try:
            if self.stt is None:
                self._build_audio()
            self.stt.load()
            self._notify("STT", "Whisper model loaded successfully.")
        except Exception as exc:  # noqa: BLE001
            self._notify("STT", f"STT failed: {exc}")

    def _test_tts(self) -> None:
        try:
            if self.tts_manager is None:
                self._build_audio()
            self.tts_manager.speak("Hello! LocalVoiceAgent is ready.")
            self._notify("TTS", "Speaking test sentence.")
        except Exception as exc:  # noqa: BLE001
            self._notify("TTS", f"TTS failed: {exc}")

    # ------------------------------------------------------------- dialogs

    def _prompt_dependency(self, name: str, purpose: str, detail: str, optional: bool) -> bool:
        dlg = YesNoDialog(name, purpose, detail, optional)
        dlg.exec()
        return dlg.result_yes

    def _run_progress(self, title: str, worker) -> None:
        dialog = ProgressDialog(title, worker)
        dialog.start()

    def _fail(self, component: str, message: str) -> None:
        """Called from any thread; recovery is marshalled to the UI thread."""
        self.bus.publish(TOPIC_ERROR, {"component": component, "message": message})
        log.error("%s: %s", component, message)
        self.fail_bridge.failed.emit(component, message)

    def _on_fail_ui(self, _component: str, _message: str) -> None:
        try:
            self.state.transition(ERROR)
        except Exception:
            pass
        QTimer.singleShot(2500, self._recover_from_error)

    def _recover_from_error(self) -> None:
        if self.state.state == ERROR:
            self.state.reset()
