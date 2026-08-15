"""Settings dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGroupBox, QLabel, QLineEdit, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from stt.whisper_engine import SUPPORTED_MODELS


class SettingsDialog(QDialog):
    def __init__(self, settings, dependency_manager=None, memory=None, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.dependency_manager = dependency_manager
        self.memory = memory
        self.setWindowTitle("LocalVoiceAgent — Settings")
        self.resize(640, 560)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self._build_general()
        self._build_voice_input()
        self._build_voice_output()
        self._build_llm()
        self._build_hotkeys()
        self._build_memory()
        self._build_tools()
        self._build_dependencies()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # ------------------------------------------------------------------ tabs

    def _add_tab(self, title: str, fields: list) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        for label, widget in fields:
            form.addRow(label, widget)
        self.tabs.addTab(page, title)
        return page

    def _build_general(self) -> None:
        s = self.settings
        self.chk_start_with_windows = QCheckBox()
        self.chk_start_with_windows.setChecked(bool(s.get("general.start_with_windows")))
        self.chk_show_widget = QCheckBox()
        self.chk_show_widget.setChecked(bool(s.get("general.show_floating_widget", True)))
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["dark", "light"])
        self.cmb_theme.setCurrentText(s.get("general.theme", "dark"))
        self._add_tab("General", [
            ("Start with Windows", self.chk_start_with_windows),
            ("Show floating widget", self.chk_show_widget),
            ("Theme", self.cmb_theme),
        ])

    def _build_voice_input(self) -> None:
        s = self.settings
        self.cmb_mic = QComboBox()
        self.cmb_mic.setEditable(True)
        self.cmb_mic.addItem(s.get("voice_input.microphone") or "Default")
        self.cmb_stt = QComboBox()
        self.cmb_stt.addItems(["whisper"])
        self.cmb_stt.setCurrentText(s.get("voice_input.stt_engine", "whisper"))
        self.cmb_whisper = QComboBox()
        self.cmb_whisper.addItems(list(SUPPORTED_MODELS))
        self.cmb_whisper.setCurrentText(s.get("voice_input.whisper_model", "small"))
        self.cmb_lang = QLineEdit(s.get("voice_input.language", "en"))
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(0, 16)
        self.spin_threads.setValue(int(s.get("voice_input.cpu_threads", 0)))
        self.spin_silence = QDoubleSpinBox()
        self.spin_silence.setRange(0.1, 5.0)
        self.spin_silence.setSingleStep(0.1)
        self.spin_silence.setValue(float(s.get("voice_input.silence_duration", 0.8)))
        self.spin_min_speech = QDoubleSpinBox()
        self.spin_min_speech.setRange(0.1, 2.0)
        self.spin_min_speech.setSingleStep(0.05)
        self.spin_min_speech.setValue(float(s.get("voice_input.minimum_speech_duration", 0.3)))
        self.spin_max_rec = QSpinBox()
        self.spin_max_rec.setRange(5, 300)
        self.spin_max_rec.setValue(int(s.get("voice_input.maximum_recording_duration", 60)))
        self.spin_sensitivity = QDoubleSpinBox()
        self.spin_sensitivity.setRange(0.0, 1.0)
        self.spin_sensitivity.setSingleStep(0.1)
        self.spin_sensitivity.setValue(float(s.get("voice_input.vad_sensitivity", 0.5)))
        self._add_tab("Voice Input", [
            ("Microphone", self.cmb_mic),
            ("STT engine", self.cmb_stt),
            ("Whisper model", self.cmb_whisper),
            ("Language", self.cmb_lang),
            ("CPU threads (0=auto)", self.spin_threads),
            ("VAD sensitivity", self.spin_sensitivity),
            ("Silence duration (s)", self.spin_silence),
            ("Min speech (s)", self.spin_min_speech),
            ("Max recording (s)", self.spin_max_rec),
        ])

    def _build_voice_output(self) -> None:
        s = self.settings
        self.cmb_speaker = QComboBox()
        self.cmb_speaker.setEditable(True)
        self.cmb_speaker.addItem(s.get("voice_output.speaker") or "Default")
        self.cmb_tts = QComboBox()
        self.cmb_tts.addItems(["kokoro", "piper"])
        self.cmb_tts.setCurrentText(s.get("voice_output.tts_engine", "kokoro"))
        self.cmb_kokoro_voice = QLineEdit(s.get("voice_output.kokoro_voice", "af_heart"))
        self.cmb_piper_voice = QLineEdit(s.get("voice_output.piper_voice", "en_US-lessac-medium"))
        self.spin_speed = QDoubleSpinBox()
        self.spin_speed.setRange(0.5, 2.0)
        self.spin_speed.setSingleStep(0.1)
        self.spin_speed.setValue(float(s.get("voice_output.speed", 1.0)))
        self.spin_volume = QDoubleSpinBox()
        self.spin_volume.setRange(0.0, 1.0)
        self.spin_volume.setSingleStep(0.05)
        self.spin_volume.setValue(float(s.get("voice_output.volume", 1.0)))
        self._add_tab("Voice Output", [
            ("Speaker", self.cmb_speaker),
            ("TTS engine", self.cmb_tts),
            ("Kokoro voice", self.cmb_kokoro_voice),
            ("Piper voice", self.cmb_piper_voice),
            ("Speed", self.spin_speed),
            ("Volume", self.spin_volume),
        ])

    def _build_llm(self) -> None:
        s = self.settings
        self.cmb_host = QLineEdit(s.get("llm.host", "http://127.0.0.1:11434"))
        self.cmb_agent = QLineEdit(s.get("llm.agent_model", "nexuz/qwen3.5-agent:4b"))
        self.cmb_reasoning = QLineEdit(s.get("llm.reasoning_model", "qwen3.5:9b"))
        self.cmb_routing = QComboBox()
        self.cmb_routing.addItems(["auto", "4b_only", "9b_only"])
        self.cmb_routing.setCurrentText(s.get("llm.routing", "auto"))
        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(1024, 32768)
        self.spin_ctx.setValue(int(s.get("llm.context_size", 4096)))
        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(0.0, 2.0)
        self.spin_temp.setSingleStep(0.1)
        self.spin_temp.setValue(float(s.get("llm.temperature", 0.2)))
        self.chk_tools = QCheckBox()
        self.chk_tools.setChecked(bool(s.get("llm.tools_enabled", True)))
        self._add_tab("LLM", [
            ("Ollama host", self.cmb_host),
            ("Agent model (4B)", self.cmb_agent),
            ("Reasoning model (9B)", self.cmb_reasoning),
            ("Routing mode", self.cmb_routing),
            ("Context size", self.spin_ctx),
            ("Temperature", self.spin_temp),
            ("Tools enabled", self.chk_tools),
        ])

    def _build_hotkeys(self) -> None:
        s = self.settings
        self.ed_ptt = QLineEdit("+".join(s.get("hotkeys.push_to_talk", ["ctrl", "win"])))
        self.ed_auto = QLineEdit("+".join(s.get("hotkeys.auto_stop", ["ctrl", "win", "space"])))
        self._add_tab("Hotkeys", [
            ("Push-to-talk", self.ed_ptt),
            ("Auto-stop", self.ed_auto),
        ])

    def _build_memory(self) -> None:
        s = self.settings
        self.chk_memory = QCheckBox()
        self.chk_memory.setChecked(bool(s.get("memory.enabled", True)))
        self.spin_retention = QSpinBox()
        self.spin_retention.setRange(7, 3650)
        self.spin_retention.setValue(int(s.get("memory.retention_days", 365)))
        self.chk_clear = QCheckBox("Clear all memories on Save")
        self._add_tab("Memory", [
            ("Enable memory", self.chk_memory),
            ("Retention (days)", self.spin_retention),
            ("", self.chk_clear),
        ])

    def _build_tools(self) -> None:
        s = self.settings
        self.chk_shell = QCheckBox()
        self.chk_shell.setChecked(bool(s.get("tools.shell_enabled", False)))
        self.chk_confirm = QCheckBox()
        self.chk_confirm.setChecked(bool(s.get("tools.confirm_destructive", True)))
        self._add_tab("Tools", [
            ("Enable shell tool (dangerous)", self.chk_shell),
            ("Confirm destructive actions", self.chk_confirm),
        ])

    def _build_dependencies(self) -> None:
        page = QWidget()
        layout = QVBoxLayout(page)
        label = QLabel("Dependencies are checked on every startup and can be "
                       "repaired from the Setup dialog.")
        label.setWordWrap(True)
        layout.addWidget(label)
        self.lbl_status = QLabel("Run a check to see current status.")
        layout.addWidget(self.lbl_status)
        self.tabs.addTab(page, "Dependencies")

    # ------------------------------------------------------------------ save

    def _save(self) -> None:
        s = self.settings
        s.update({
            "general": {
                "start_with_windows": self.chk_start_with_windows.isChecked(),
                "show_floating_widget": self.chk_show_widget.isChecked(),
                "theme": self.cmb_theme.currentText(),
            },
            "voice_input": {
                "microphone": self.cmb_mic.currentText() if self.cmb_mic.currentText() != "Default" else None,
                "stt_engine": self.cmb_stt.currentText(),
                "whisper_model": self.cmb_whisper.currentText(),
                "language": self.cmb_lang.text(),
                "cpu_threads": self.spin_threads.value(),
                "vad_sensitivity": self.spin_sensitivity.value(),
                "silence_duration": self.spin_silence.value(),
                "minimum_speech_duration": self.spin_min_speech.value(),
                "maximum_recording_duration": self.spin_max_rec.value(),
            },
            "voice_output": {
                "speaker": self.cmb_speaker.currentText() if self.cmb_speaker.currentText() != "Default" else None,
                "tts_engine": self.cmb_tts.currentText(),
                "kokoro_voice": self.cmb_kokoro_voice.text(),
                "piper_voice": self.cmb_piper_voice.text(),
                "speed": self.spin_speed.value(),
                "volume": self.spin_volume.value(),
            },
            "llm": {
                "host": self.cmb_host.text(),
                "agent_model": self.cmb_agent.text(),
                "reasoning_model": self.cmb_reasoning.text(),
                "routing": self.cmb_routing.currentText(),
                "context_size": self.spin_ctx.value(),
                "temperature": self.spin_temp.value(),
                "tools_enabled": self.chk_tools.isChecked(),
            },
            "hotkeys": {
                "push_to_talk": self.ed_ptt.text().split("+"),
                "auto_stop": self.ed_auto.text().split("+"),
            },
            "memory": {
                "enabled": self.chk_memory.isChecked(),
                "retention_days": self.spin_retention.value(),
            },
            "tools": {
                "shell_enabled": self.chk_shell.isChecked(),
                "confirm_destructive": self.chk_confirm.isChecked(),
            },
        })
        if self.chk_clear.isChecked() and self.memory is not None:
            deleted = self.memory.clear_memories()
            self.memory.log_event("info", "settings", f"Cleared {deleted} memories")
        self.accept()
