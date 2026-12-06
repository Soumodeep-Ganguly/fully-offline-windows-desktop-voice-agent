"""Settings dialog — sections navigated from a left-hand sidebar."""

from __future__ import annotations

import secrets
import threading
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QFrame, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)


def make_searchable_combo(combo: QComboBox, placeholder: str = "Search models…") -> None:
    """Turn an editable combo into a type-to-filter model picker.

    Matching is case-insensitive and contains-based, so typing ``flash``
    finds ``gemini-2.5-flash``. Call again after repopulating the items: the
    completer wraps the combo's model, whose rows are replaced by clear()/
    addItems().
    """
    combo.setEditable(True)
    combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
    completer = QCompleter(combo.model(), combo)
    completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
    completer.setFilterMode(Qt.MatchFlag.MatchContains)
    completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
    completer.setMaxVisibleItems(15)
    combo.setCompleter(completer)
    combo.lineEdit().setPlaceholderText(placeholder)


class _ImportProgress:
    """Tiny modal-ish progress surface for the Live2D model importer
    (copies are fast — no worker thread needed, just event-loop pumping)."""

    def __init__(self, parent=None) -> None:
        self.dialog = QDialog(parent)
        self.dialog.setWindowTitle("Importing Live2D models")
        layout = QVBoxLayout(self.dialog)
        self.label = QLabel("Scanning...")
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        layout.addWidget(self.bar)
        self.dialog.resize(380, 100)
        self.dialog.show()

    def callback(self, percent: float, message: str) -> None:
        self.label.setText(message)

        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()

    def close(self) -> None:
        self.dialog.accept()

from app.config import AGENT_NAME_SUGGESTIONS
from audio.microphone import Microphone
from audio.speaker import Speaker
from net.ws_server import lan_ip
from stt.whisper_engine import SUPPORTED_MODELS
from ui.pair_dialog import qr_pixmap

DEFAULT_LOCAL_MODELS = [
    "qwen3.5:0.8b", "qwen3.5:2b", "qwen3.5:4b", "qwen3.5:9b", "qwen3.5:27b",
    "gemma4:e2b", "gemma4:e4b", "gemma4:12b", "nemotron-3-nano:4b",
]
DEFAULT_CLOUD_MODELS = [
    "gemma4:cloud", "gemma4:31b-cloud", "deepseek-v4-flash:cloud",
    "glm-5.2:cloud", "glm-5.1:cloud", "minimax-m2.7:cloud", "minimax-m3:cloud",
    "qwen3.5:cloud", "qwen3.5:397b-cloud", "nemotron-3-nano:30b-cloud",
]

# Whisper languages: (display label, ISO code stored in config).
# "" means auto-detect (faster-whisper treats a falsy language as None).
STT_LANGUAGES = [
    ("Auto-detect", ""),
    ("English", "en"),
    ("German", "de"),
    ("French", "fr"),
    ("Spanish", "es"),
    ("Italian", "it"),
    ("Portuguese", "pt"),
    ("Dutch", "nl"),
    ("Polish", "pl"),
    ("Russian", "ru"),
    ("Ukrainian", "uk"),
    ("Turkish", "tr"),
    ("Arabic", "ar"),
    ("Hindi", "hi"),
    ("Japanese", "ja"),
    ("Korean", "ko"),
    ("Chinese", "zh"),
]

# Kokoro v1.0 voices shipped in voices-v1.0.bin.
KOKORO_VOICES = [
    "af_heart", "af_bella", "af_nicole", "af_nova", "af_sky", "af_alloy",
    "af_aoede", "af_jessica", "af_kore", "af_river", "af_sarah",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]

# Common Piper voice packs (medium quality unless noted).
PIPER_VOICES = [
    "en_US-lessac-medium", "en_US-amy-medium", "en_US-ryan-high",
    "en_US-arctic-medium", "en_US-hfc_female-medium", "en_US-joe-medium",
    "en_GB-alan-medium", "en_GB-alba-medium", "en_GB-northern_english_male-medium",
    "de_DE-thorsten-medium", "es_ES-sharvard-medium", "fr_FR-siwis-medium",
    "it_IT-riccardo-x_low", "pt_BR-faber-medium", "ru_RU-irina-medium",
    "tr_TR-dfki-medium", "uk_UA-ukrainian_tts-medium", "zh_CN-huayan-medium",
]

# Typical Ollama endpoints.
OLLAMA_HOSTS = [
    "http://127.0.0.1:11434",
    "http://localhost:11434",
]


class SettingsDialog(QDialog):
    # Emitted from the model-listing/health worker threads; Qt queues them
    # back onto the dialog's (UI) thread.
    models_fetched = Signal(object)
    health_checked = Signal(object)

    def __init__(self, settings, dependency_manager=None, memory=None, parent=None,
                 cloud_auth_failed: bool = False) -> None:
        super().__init__(parent)
        self.settings = settings
        self.dependency_manager = dependency_manager
        self.memory = memory
        self.cloud_auth_failed = cloud_auth_failed
        self.setWindowTitle("LocalVoiceAgent — Settings")
        self.resize(640, 560)

        layout = QVBoxLayout(self)
        content = QHBoxLayout()
        layout.addLayout(content)

        # Sidebar navigation: section list on the left, pages on the right.
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("settingsSidebar")
        self.sidebar.setFixedWidth(150)
        self.sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages = QStackedWidget()
        # Pages live in a scroll area so the window can be resized freely:
        # a long hint label or model id would otherwise set a minimum width
        # wider than the screen, which made the dialog look unresizable.
        self.pages_scroll = QScrollArea()
        self.pages_scroll.setWidgetResizable(True)
        self.pages_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.pages_scroll.setWidget(self.pages)
        content.addWidget(self.sidebar)
        content.addWidget(self.pages_scroll, 1)
        self.sidebar.currentRowChanged.connect(self._on_section_changed)

        self._build_general()
        self._build_character()
        self._build_voice_input()
        self._build_voice_output()
        self._build_llm()
        self._build_hotkeys()
        self._build_wakeword()
        self._build_mobile()
        self._build_memory()
        self._build_tools()
        self._build_dependencies()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # No single widget may dictate the window width: combos shrink instead
        # of sizing to their longest entry, and long labels wrap.
        for combo in self.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        for label in self.findChildren(QLabel):
            if len(label.text()) > 40:
                label.setWordWrap(True)
        self.setMinimumSize(560, 420)
        self.setSizeGripEnabled(True)

        if self.sidebar.count() > 0:
            self.sidebar.setCurrentRow(0)

    def _on_section_changed(self, row: int) -> None:
        self.pages.setCurrentIndex(max(0, row))

    # --------------------------------------------------------------- sections

    def _add_page(self, title: str, page: QWidget) -> QWidget:
        """Register an already-built page under a sidebar entry."""
        self.pages.addWidget(page)
        self.sidebar.addItem(title)
        return page

    def _add_tab(self, title: str, fields: list) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        for label, widget in fields:
            form.addRow(label, widget)
        return self._add_page(title, page)

    @staticmethod
    def _fill_device_combo(combo: QComboBox, devices: list[dict], current: str | None) -> None:
        """Populate a non-editable dropdown with the available audio devices
        (plus "Default"), preserving the saved selection if it still exists."""
        combo.addItem("Default")
        seen: set[str] = set()
        for dev in devices:
            name = dev.get("name", "")
            if name and name not in seen:
                seen.add(name)
                combo.addItem(name)
        if current and combo.findText(current) >= 0:
            combo.setCurrentText(current)
        elif current:
            combo.addItem(current)
            combo.setCurrentText(current)

    @staticmethod
    def _select_current(combo: QComboBox, current: str) -> None:
        """Select ``current`` in a choices dropdown, appending it if the saved
        value is no longer one of the choices."""
        if current and combo.findText(current) >= 0:
            combo.setCurrentText(current)
        elif current:
            combo.addItem(current)
            combo.setCurrentText(current)

    @staticmethod
    def _slider_row(value: int, minimum: int, maximum: int, fmt):
        """A horizontal slider plus a live value readout."""
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setSingleStep(5)
        slider.setPageStep(10)
        slider.setValue(max(minimum, min(maximum, value)))
        label = QLabel(fmt(slider.value()))
        label.setMinimumWidth(46)
        label.setStyleSheet("color: #94a3b8;")
        slider.valueChanged.connect(lambda v: label.setText(fmt(v)))
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(slider, 1)
        layout.addWidget(label)
        return row, slider, label

    def _build_character(self) -> None:
        from ui.character_widget import CHARACTER_PRESETS, render_preview

        s = self.settings
        page = QWidget()
        layout = QVBoxLayout(page)

        row = QHBoxLayout()
        form = QFormLayout()

        self.cmb_char_engine = QComboBox()
        self.cmb_char_engine.addItem("Built-in (procedural)", "procedural")
        self.cmb_char_engine.addItem("Live2D model", "live2d")
        eng_idx = self.cmb_char_engine.findData(
            s.get("character.engine", "procedural"))
        self.cmb_char_engine.setCurrentIndex(max(0, eng_idx))
        form.addRow("Engine", self.cmb_char_engine)

        self.cmb_l2d_model = QComboBox()
        self._refresh_l2d_models()
        form.addRow("Live2D model", self.cmb_l2d_model)

        self.btn_import_l2d = QPushButton("Import models...")
        self.btn_import_l2d.setToolTip(
            "Scan the project's live2d folder (or any folder you choose) "
            "and copy valid Cubism 3+ model packs into the app's models "
            "directory.")
        self.btn_import_l2d.clicked.connect(self._import_live2d_models)
        form.addRow("", self.btn_import_l2d)

        self.cmb_character = QComboBox()
        for pid, preset in CHARACTER_PRESETS.items():
            self.cmb_character.addItem(preset["label"], pid)
        saved = str(s.get("character.preset", "luna"))
        idx = self.cmb_character.findData(saved)
        self.cmb_character.setCurrentIndex(max(0, idx))
        self.cmb_character.currentIndexChanged.connect(self._on_character_changed)
        form.addRow("Built-in character", self.cmb_character)

        self.chk_char_enabled = QCheckBox()
        self.chk_char_enabled.setChecked(bool(s.get("character.enabled", True)))
        form.addRow("Show character", self.chk_char_enabled)

        # Sliders (not spin boxes) so size and lip sync can be dialed in by
        # eye while the character is visible next to the dialog.
        scale_row, self.sld_char_scale, self.lbl_char_scale = self._slider_row(
            int(round(float(s.get("character.scale", 1.0)) * 100)), 50, 200,
            lambda v: f"{v / 100:.2f}×")
        form.addRow("Avatar size", scale_row)

        lip_row, self.sld_lip_sync, self.lbl_lip_sync = self._slider_row(
            int(round(float(s.get("character.lip_sync_gain", 1.0)) * 100)),
            50, 250, lambda v: f"{v / 100:.2f}×")
        self.sld_lip_sync.setToolTip(
            "How far the mouth opens for the voice. Raise it if the lips "
            "barely move; lower it if the mouth flaps too wide.")
        form.addRow("Lip-sync sensitivity", lip_row)
        row.addLayout(form)

        # Live thumbnail of the selected character.
        self.lbl_char_preview = QLabel()
        self.lbl_char_preview.setMinimumSize(140, 200)
        self.lbl_char_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._update_character_preview()
        row.addWidget(self.lbl_char_preview)
        layout.addLayout(row)

        hint = QLabel("The character reacts to the agent: it listens while "
                      "blue, thinks while purple, speaks (with lip sync) "
                      "while green, follows your cursor with its eyes, dances "
                      "a little when music is playing and slumps onto the "
                      "island when left alone. Live2D mode renders a real "
                      "Cubism model (moc3); it falls back to the built-in "
                      "character when no model is available.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #94a3b8;")
        layout.addWidget(hint)
        layout.addStretch(1)
        self._add_page("Character", page)

    # ------------------------------------------------------- live2d helpers

    def _live2d_models_dir(self):
        from utils.platform import ensure_directories

        return ensure_directories()["models"]

    def _refresh_l2d_models(self) -> None:
        from setup.live2d_models import installed_models

        self.cmb_l2d_model.clear()
        try:
            installed = installed_models(self._live2d_models_dir())
        except Exception:
            installed = {}
        for name, info in sorted(installed.items()):
            self.cmb_l2d_model.addItem(info.label, name)
        saved = str(self.settings.get("character.live2d_model", ""))
        if saved:
            idx = self.cmb_l2d_model.findData(saved)
            if idx >= 0:
                self.cmb_l2d_model.setCurrentIndex(idx)
            else:
                self.cmb_l2d_model.addItem(saved, saved)
                self.cmb_l2d_model.setCurrentIndex(
                    self.cmb_l2d_model.count() - 1)
        if not self.cmb_l2d_model.count():
            self.cmb_l2d_model.addItem("(no models imported)", "")

    def _import_live2d_models(self) -> None:
        """Copy valid packs from the repo's live2d folder (or a folder the
        user picks) into the app's models directory."""
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        from setup.live2d_models import (
            import_all, repo_model_sources,
        )

        sources = repo_model_sources()
        if not sources:
            chosen = QFileDialog.getExistingDirectory(
                self, "Choose a folder containing Live2D model packs")
            if not chosen:
                return
            sources = [Path(chosen)]
        progress = _ImportProgress(self)
        imported = import_all(sources, self._live2d_models_dir(),
                              progress=progress.callback)
        progress.close()
        self._refresh_l2d_models()
        if imported:
            QMessageBox.information(
                self, "Live2D", "Imported: " + ", ".join(imported))
        else:
            QMessageBox.information(
                self, "Live2D",
                "No new valid models found (already-imported or invalid "
                "packs are skipped).")

    def _on_character_changed(self) -> None:
        self._update_character_preview()

    def _update_character_preview(self) -> None:
        from ui.character_widget import render_preview

        pid = self.cmb_character.currentData() or "luna"
        image = render_preview(pid, 120)
        from PySide6.QtGui import QPixmap

        self.lbl_char_preview.setPixmap(QPixmap.fromImage(image))

    def _build_general(self) -> None:
        s = self.settings
        self.chk_start_with_windows = QCheckBox()
        self.chk_start_with_windows.setChecked(bool(s.get("general.start_with_windows")))
        self.chk_show_widget = QCheckBox()
        self.chk_show_widget.setChecked(bool(s.get("general.show_floating_widget", True)))
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["dark", "light"])
        self.cmb_theme.setCurrentText(s.get("general.theme", "dark"))
        self.cmb_agent_name = QComboBox()
        self.cmb_agent_name.setEditable(True)
        self.cmb_agent_name.addItems(AGENT_NAME_SUGGESTIONS)
        self._select_current(self.cmb_agent_name, s.get("general.agent_name", "Luna"))
        self.ed_user_name = QLineEdit(s.get("general.user_name", ""))
        self.ed_user_name.setPlaceholderText("e.g. Alex")
        self._add_tab("General", [
            ("Assistant name", self.cmb_agent_name),
            ("What it calls you", self.ed_user_name),
            ("Start with Windows", self.chk_start_with_windows),
            ("Show floating widget", self.chk_show_widget),
            ("Theme", self.cmb_theme),
        ])

    def _build_voice_input(self) -> None:
        s = self.settings
        self.cmb_mic = QComboBox()
        self._fill_device_combo(self.cmb_mic, Microphone().list_devices(),
                                s.get("voice_input.microphone"))
        self.cmb_stt = QComboBox()
        self.cmb_stt.addItems(["whisper"])
        self.cmb_stt.setCurrentText(s.get("voice_input.stt_engine", "whisper"))
        self.cmb_whisper = QComboBox()
        self.cmb_whisper.addItems(list(SUPPORTED_MODELS))
        self.cmb_whisper.setCurrentText(s.get("voice_input.whisper_model", "small"))
        self.cmb_lang = QComboBox()
        for label, code in STT_LANGUAGES:
            self.cmb_lang.addItem(label, code)
        saved_lang = s.get("voice_input.language", "en")
        lang_idx = self.cmb_lang.findData(saved_lang)
        # Unknown saved codes are appended so nothing is silently lost.
        if lang_idx < 0 and saved_lang:
            self.cmb_lang.addItem(saved_lang, saved_lang)
            lang_idx = self.cmb_lang.count() - 1
        self.cmb_lang.setCurrentIndex(max(0, lang_idx))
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
        self._fill_device_combo(self.cmb_speaker, Speaker().list_devices(),
                                s.get("voice_output.speaker"))
        self.cmb_tts = QComboBox()
        self.cmb_tts.addItems(["kokoro", "piper"])
        self.cmb_tts.setCurrentText(s.get("voice_output.tts_engine", "kokoro"))
        self.cmb_kokoro_voice = QComboBox()
        self.cmb_kokoro_voice.addItems(KOKORO_VOICES)
        self._select_current(self.cmb_kokoro_voice,
                             s.get("voice_output.kokoro_voice", "af_heart"))
        self.cmb_piper_voice = QComboBox()
        self.cmb_piper_voice.addItems(PIPER_VOICES)
        self._select_current(self.cmb_piper_voice,
                             s.get("voice_output.piper_voice", "en_US-lessac-medium"))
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
        self.cmb_connectivity = QComboBox()
        self.cmb_connectivity.addItem("Hybrid — cloud when online", "hybrid")
        self.cmb_connectivity.addItem("Fully online", "online")
        self.cmb_connectivity.addItem("Fully offline", "offline")
        cur = s.get("llm.connectivity", "hybrid")
        idx = self.cmb_connectivity.findData(cur)
        self.cmb_connectivity.setCurrentIndex(max(0, idx))

        from ollama.providers import PROVIDERS

        self.cmb_llm_provider = QComboBox()
        for pid, meta in PROVIDERS.items():
            self.cmb_llm_provider.addItem(meta["label"], pid)
        prov_idx = self.cmb_llm_provider.findData(s.get("llm.provider", "ollama"))
        self.cmb_llm_provider.setCurrentIndex(max(0, prov_idx))
        self.cmb_llm_provider.currentIndexChanged.connect(self._on_llm_provider_changed)

        # Host / local / cloud rows (Ollama family).
        self.cmb_host = QComboBox()
        self.cmb_host.addItems(OLLAMA_HOSTS)
        # A saved custom host (e.g. another machine on the LAN) is appended
        # so it stays selectable.
        self._select_current(self.cmb_host,
                             s.get("llm.host", "http://127.0.0.1:11434"))
        self.cmb_local = QComboBox()
        self.cmb_local.addItems(s.get("llm.local_model_choices", DEFAULT_LOCAL_MODELS))
        self._select_current(self.cmb_local, s.get("llm.local_model", "qwen3.5:4b"))
        self.cmb_cloud = QComboBox()
        self.cmb_cloud.addItems(s.get("llm.cloud_model_choices", DEFAULT_CLOUD_MODELS))
        self._select_current(self.cmb_cloud,
                             s.get("llm.cloud_model", "deepseek-v4-flash:cloud"))

        # Hosted provider rows. Every provider's key is kept in memory so
        # switching providers in the dialog never loses a typed key.
        from ollama.providers import known_models

        self._provider_keys = {pid: s.api_key(pid) for pid in PROVIDERS
                               if pid != "ollama"}
        self._fetched_models = {pid: list(s.provider_models(pid)) for pid in PROVIDERS}
        self._model_fetching = False
        self._health_checking = False
        self._current_llm_provider = None
        saved_prov = self.cmb_llm_provider.currentData() or "ollama"
        # Remember each provider's chosen model while the dialog is open.
        self._provider_selected = {saved_prov: s.get("llm.provider_model", "")}

        self.cmb_provider_model = QComboBox()
        make_searchable_combo(self.cmb_provider_model)
        self.btn_load_models = QPushButton("Load models")
        self.btn_load_models.clicked.connect(self._load_provider_models)
        self.btn_test_provider = QPushButton("Test")
        self.btn_test_provider.setToolTip(
            "Check the API key and model before saving")
        self.btn_test_provider.clicked.connect(self._test_provider)
        self.lbl_model_status = QLabel("")
        self.lbl_model_status.setWordWrap(True)
        self.lbl_model_status.setStyleSheet("color: #94a3b8;")
        self.ed_provider_key = QLineEdit(self._provider_keys.get(saved_prov, ""))
        self.ed_provider_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.lbl_provider_key_hint = QLabel("")
        self.lbl_provider_key_hint.setWordWrap(True)
        self.lbl_provider_key_hint.setOpenExternalLinks(True)
        self.lbl_provider_key_hint.setStyleSheet("color: #94a3b8;")
        self._populate_provider_models(
            saved_prov, self._provider_selected[saved_prov] or
            next(iter(known_models(saved_prov, s)), ""))

        model_row = QWidget()
        model_layout = QHBoxLayout(model_row)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.addWidget(self.cmb_provider_model, 1)
        model_layout.addWidget(self.btn_load_models)
        model_layout.addWidget(self.btn_test_provider)

        self.spin_ctx = QSpinBox()
        self.spin_ctx.setRange(1024, 32768)
        self.spin_ctx.setValue(int(s.get("llm.context_size", 4096)))
        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(0.0, 2.0)
        self.spin_temp.setSingleStep(0.1)
        self.spin_temp.setValue(float(s.get("llm.temperature", 0.2)))
        self.chk_tools = QCheckBox()
        self.chk_tools.setChecked(bool(s.get("llm.tools_enabled", True)))

        # Active provider/model readout (also shown in the tray tooltip).
        self.lbl_active_llm = QLabel(
            f"{s.provider_label} · {s.active_model_label() or 'no model'}")
        self.lbl_active_llm.setStyleSheet("color: #22c55e;")

        # Failover order across hosted providers (only ones with a key run).
        self.lst_fallback = QListWidget()
        self.lst_fallback.setFixedHeight(96)
        for pid in s.fallback_order:
            item = QListWidgetItem(PROVIDERS.get(pid, {}).get("label", pid))
            item.setData(Qt.ItemDataRole.UserRole, pid)
            self.lst_fallback.addItem(item)
        self.btn_fallback_up = QPushButton("Up")
        self.btn_fallback_up.clicked.connect(lambda: self._move_fallback(-1))
        self.btn_fallback_down = QPushButton("Down")
        self.btn_fallback_down.clicked.connect(lambda: self._move_fallback(1))
        order_buttons = QVBoxLayout()
        order_buttons.setContentsMargins(0, 0, 0, 0)
        order_buttons.addWidget(self.btn_fallback_up)
        order_buttons.addWidget(self.btn_fallback_down)
        order_buttons.addStretch(1)
        fallback_row = QWidget()
        fallback_layout = QHBoxLayout(fallback_row)
        fallback_layout.setContentsMargins(0, 0, 0, 0)
        fallback_layout.addWidget(self.lst_fallback, 1)
        fallback_layout.addLayout(order_buttons)

        page = QWidget()
        form = QFormLayout(page)
        form.addRow("Connection", self.cmb_connectivity)
        form.addRow("Active now", self.lbl_active_llm)
        form.addRow("Provider", self.cmb_llm_provider)
        form.addRow("Provider model", model_row)
        form.addRow("API key", self.ed_provider_key)
        form.addRow("", self.lbl_provider_key_hint)
        form.addRow("", self.lbl_model_status)
        form.addRow("Ollama host", self.cmb_host)
        form.addRow("Local model (offline)", self.cmb_local)
        form.addRow("Cloud model (online)", self.cmb_cloud)
        form.addRow("Context size", self.spin_ctx)
        form.addRow("Temperature", self.spin_temp)
        form.addRow("Tools enabled", self.chk_tools)
        form.addRow("Fallback order", fallback_row)

        # Last failure per provider (persisted by FallbackClient and the
        # Test / Load models buttons) — makes a broken key or model visible.
        self.lst_provider_errors = QListWidget()
        self.lst_provider_errors.setFixedHeight(80)
        self._refresh_provider_errors()
        form.addRow("Provider errors", self.lst_provider_errors)
        hint = QLabel("Hybrid uses the cloud model when online and the local "
                      "model offline. Fully online needs no local model; "
                      "fully offline ignores the cloud entirely.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #94a3b8;")
        form.addRow("", hint)
        self._add_page("LLM", page)
        self.models_fetched.connect(self._on_models_fetched)
        self.health_checked.connect(self._on_health_checked)
        self._on_llm_provider_changed()

    def _refresh_provider_errors(self) -> None:
        from ollama.providers import PROVIDERS

        errors = self.settings.provider_errors()
        self.lst_provider_errors.clear()
        if not errors:
            empty = QListWidgetItem("No provider errors recorded.")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.lst_provider_errors.addItem(empty)
            return
        for pid, entry in errors.items():
            label = PROVIDERS.get(pid, {}).get("label", pid)
            when = entry.get("at", "").replace("T", " ")[:16]
            text = f"{label} · {when} — {entry.get('message', '')}"
            item = QListWidgetItem(text)
            item.setToolTip(text)
            self.lst_provider_errors.addItem(item)

    def _move_fallback(self, direction: int) -> None:
        """Move the selected provider up/down in the failover order."""
        row = self.lst_fallback.currentRow()
        target = row + direction
        if row < 0 or not 0 <= target < self.lst_fallback.count():
            return
        item = self.lst_fallback.takeItem(row)
        self.lst_fallback.insertItem(target, item)
        self.lst_fallback.setCurrentRow(target)

    def _populate_provider_models(self, provider: str, selected: str = "") -> None:
        """Fill the model picker with known + previously fetched ids."""
        from ollama.providers import known_models

        models = list(known_models(provider, self.settings))
        for model in self._fetched_models.get(provider, []):
            if model not in models:
                models.append(model)
        # Recently saved models go first, so switching back is one click.
        recents = self.settings.recent_models(provider)
        models = recents + [m for m in models if m not in recents]
        self.cmb_provider_model.blockSignals(True)
        self.cmb_provider_model.clear()
        self.cmb_provider_model.addItems(models)
        if selected.strip():
            self.cmb_provider_model.setCurrentText(selected.strip())
        self.cmb_provider_model.blockSignals(False)
        # clear()/addItems() replaced the model rows the completer wrapped.
        make_searchable_combo(self.cmb_provider_model)
        if selected.strip():
            self.cmb_provider_model.setCurrentText(selected.strip())
            self._provider_selected[provider] = selected.strip()

    def _on_llm_provider_changed(self, *_args) -> None:
        """Swap the key field and model list to the selected provider."""
        from ollama.providers import PROVIDERS

        provider = self.cmb_llm_provider.currentData() or "ollama"
        if self._current_llm_provider not in (None, provider):
            self._provider_keys[self._current_llm_provider] = \
                self.ed_provider_key.text().strip()
        self._current_llm_provider = provider

        meta = PROVIDERS.get(provider, {})
        hosted = provider != "ollama"
        self.ed_provider_key.setEnabled(True)
        self.ed_provider_key.setVisible(hosted)
        self.btn_load_models.setVisible(hosted)
        self.btn_test_provider.setVisible(hosted)
        self.cmb_provider_model.setEnabled(hosted)
        if hosted:
            self.ed_provider_key.setText(self._provider_keys.get(provider, ""))
            key_url = meta.get("key_url") or meta.get("base_url", "")
            self.lbl_provider_key_hint.setText(
                f'Get an API key at <a href="{key_url}">{key_url}</a>.'
                if meta.get("key_url") else "")
            self.lbl_provider_key_hint.setVisible(True)
        else:
            self.ed_provider_key.clear()
            self.lbl_provider_key_hint.setText(
                "Ollama runs locally (or via Ollama Cloud with "
                "<code>ollama signin</code>) — no API key needed.")
            self.lbl_provider_key_hint.setVisible(True)
        self._set_model_status("")
        self._populate_provider_models(
            provider, self._provider_selected.get(provider, ""))

    def _load_provider_models(self) -> None:
        """Fetch the provider's /models list without blocking the UI."""
        provider = self.cmb_llm_provider.currentData() or "ollama"
        if provider == "ollama":
            return
        key = self.ed_provider_key.text().strip()
        if not key:
            self.lbl_model_status.setText("Enter an API key first.")
            return
        if self._model_fetching:
            return
        self._model_fetching = True
        self.btn_load_models.setEnabled(False)
        self._set_model_status("Loading models…")

        def worker() -> None:
            from ollama.providers import fetch_models

            try:
                models = fetch_models(provider, key)
            except Exception as exc:  # noqa: BLE001 - surfaced in the dialog
                self.models_fetched.emit({"provider": provider, "error": str(exc)})
                return
            self.models_fetched.emit({"provider": provider, "models": models})

        threading.Thread(target=worker, name="model-fetch", daemon=True).start()

    def _on_models_fetched(self, payload: dict) -> None:
        self._model_fetching = False
        self.btn_load_models.setEnabled(True)
        provider = payload.get("provider") or ""
        error = payload.get("error")
        if error:
            self.settings.record_provider_error(provider, f"Load models failed: {error}")
            self._refresh_provider_errors()
            self._set_model_status(f"Could not load models: {error}", ok=False)
            return
        models = payload.get("models") or []
        self._fetched_models[provider] = list(models)
        if (self.cmb_llm_provider.currentData() or "ollama") == provider:
            self._populate_provider_models(
                provider, self.cmb_provider_model.currentText().strip())
        self._set_model_status(
            f"{len(models)} chat models available." if models
            else "The provider returned no chat models.")

    def _set_model_status(self, text: str, ok: bool | None = None) -> None:
        color = "#22c55e" if ok is True else "#f87171" if ok is False else "#94a3b8"
        self.lbl_model_status.setStyleSheet(f"color: {color};")
        self.lbl_model_status.setText(text)

    def _test_provider(self) -> None:
        """Verify the selected provider's key and model without saving."""
        provider = self.cmb_llm_provider.currentData() or "ollama"
        key = self.ed_provider_key.text().strip() if provider != "ollama" else ""
        model = (self.cmb_provider_model.currentText().strip()
                 if provider != "ollama" else self.settings.local_model)
        if provider != "ollama" and not key:
            self._set_model_status("Enter an API key first.", ok=False)
            return
        if self._health_checking:
            return
        self._health_checking = True
        self.btn_test_provider.setEnabled(False)
        self._set_model_status("Testing connection…")

        def worker() -> None:
            from ollama.providers import check_provider

            try:
                ok, message = check_provider(provider, key, model)
            except Exception as exc:  # noqa: BLE001 - surfaced in the dialog
                ok, message = False, str(exc)
            self.health_checked.emit({"provider": provider, "ok": ok,
                                      "message": message})

        threading.Thread(target=worker, name="provider-health", daemon=True).start()

    def _on_health_checked(self, payload: dict) -> None:
        self._health_checking = False
        self.btn_test_provider.setEnabled(True)
        ok = bool(payload.get("ok"))
        if not ok:
            self.settings.record_provider_error(
                payload.get("provider") or self.settings.provider,
                payload.get("message", "Health check failed"))
            self._refresh_provider_errors()
        self._set_model_status(payload.get("message", ""), ok=ok)

    def _build_hotkeys(self) -> None:
        s = self.settings
        self.ed_ptt = QLineEdit("+".join(s.get("hotkeys.push_to_talk", ["ctrl", "win"])))
        self.ed_auto = QLineEdit("+".join(s.get("hotkeys.auto_stop", ["ctrl", "win", "space"])))
        self._add_tab("Hotkeys", [
            ("Push-to-talk", self.ed_ptt),
            ("Auto-stop", self.ed_auto),
        ])

    def _wake_phrase_text(self) -> str:
        """The phrase shown here is derived, never stored: "Hey <name>"."""
        name_box = getattr(self, "cmb_agent_name", None)
        name = name_box.currentText() if name_box is not None else self.settings.agent_name
        return self.settings.wake_phrase_for(name)

    def _update_wake_phrase_label(self, *_args) -> None:
        label = getattr(self, "lbl_wake_phrase", None)
        if label is None:
            return
        label.setText(f"{self._wake_phrase_text()}  (follows the assistant name)")

    def _build_wakeword(self) -> None:
        s = self.settings
        self.chk_wake = QCheckBox("Listen for the wake phrase")
        self.chk_wake.setChecked(bool(s.get("wakeword.enabled", False)))
        self.lbl_wake_phrase = QLabel()
        self.lbl_wake_phrase.setWordWrap(True)
        self._update_wake_phrase_label()
        name_box = getattr(self, "cmb_agent_name", None)
        if name_box is not None:
            name_box.currentTextChanged.connect(self._update_wake_phrase_label)

        self.cmb_wake_engine = QComboBox()
        self.cmb_wake_engine.addItem("Whisper (built in)", "whisper")
        self.cmb_wake_engine.addItem("openwakeword (low power)", "openwakeword")
        engine = str(s.get("wakeword.engine", "whisper"))
        index = self.cmb_wake_engine.findData(engine)
        self.cmb_wake_engine.setCurrentIndex(index if index >= 0 else 0)

        self.spin_wake_threshold = QDoubleSpinBox()
        self.spin_wake_threshold.setRange(0.30, 0.95)
        self.spin_wake_threshold.setSingleStep(0.05)
        self.spin_wake_threshold.setDecimals(2)
        self.spin_wake_threshold.setValue(float(s.get("wakeword.threshold", 0.55)))

        hint = QLabel("The phrase is always 'Hey' plus the assistant's name from "
                      "the General page, so renaming it renames the phrase too. "
                      "Threshold applies to the openwakeword engine; the Whisper "
                      "engine matches the phrase in the transcript. Changes take "
                      "effect when you save.")
        hint.setWordWrap(True)

        self._add_tab("Wake word", [
            ("Enable hands-free listening", self.chk_wake),
            ("Phrase", self.lbl_wake_phrase),
            ("Engine", self.cmb_wake_engine),
            ("Threshold", self.spin_wake_threshold),
            ("", hint),
        ])

    def _build_mobile(self) -> None:
        s = self.settings
        self.chk_mobile = QCheckBox("Serve the phone remote on this network")
        self.chk_mobile.setChecked(bool(s.get("mobile.enabled", False)))

        self.spin_mobile_port = QSpinBox()
        self.spin_mobile_port.setRange(1024, 65535)
        self.spin_mobile_port.setValue(int(s.get("mobile.port", 8765)))

        self.ed_mobile_token = QLineEdit(str(s.get("mobile.token", "") or ""))
        self.ed_mobile_token.setPlaceholderText("generated automatically on first start")
        self.btn_mobile_token = QPushButton("Generate new")
        self.btn_mobile_token.clicked.connect(self._regenerate_mobile_token)
        token_row = QWidget()
        token_layout = QHBoxLayout(token_row)
        token_layout.setContentsMargins(0, 0, 0, 0)
        token_layout.addWidget(self.ed_mobile_token, 1)
        token_layout.addWidget(self.btn_mobile_token)

        hint = QLabel("Scan the pairing code below with the phone app, or use "
                      "Pair Phone (QR Code) from the tray. Saving restarts the "
                      "bridge; Windows will ask to allow the port on private "
                      "networks. A new token disconnects phones that were "
                      "already paired.")
        hint.setWordWrap(True)

        host = str(s.get("mobile.host", "0.0.0.0") or "0.0.0.0")
        self._mobile_host = lan_ip() if host in ("0.0.0.0", "::") else host
        self.lbl_mobile_qr = QLabel()
        self.lbl_mobile_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_mobile_qr.setMinimumHeight(190)
        self.spin_mobile_port.valueChanged.connect(self._refresh_mobile_qr)
        self.ed_mobile_token.textChanged.connect(self._refresh_mobile_qr)

        self._add_tab("Mobile", [
            ("Enable phone remote", self.chk_mobile),
            ("Port", self.spin_mobile_port),
            ("Pairing token", token_row),
            ("", hint),
            ("Pairing code", self.lbl_mobile_qr),
        ])
        self._refresh_mobile_qr()

    def _regenerate_mobile_token(self) -> None:
        self.ed_mobile_token.setText(secrets.token_urlsafe(18))

    def _mobile_url(self) -> str:
        """The bridge URL these fields will produce once saved."""
        token = self.ed_mobile_token.text().strip()
        query = f"?token={token}" if token else ""
        return f"ws://{self._mobile_host}:{self.spin_mobile_port.value()}{query}"

    def _refresh_mobile_qr(self, *_args) -> None:
        if not self.ed_mobile_token.text().strip():
            self.lbl_mobile_qr.clear()
            self.lbl_mobile_qr.setText(
                "The token is created when the bridge first starts. Save these "
                "settings, then reopen Settings to see the pairing code.")
            return
        self.lbl_mobile_qr.setText("")
        self.lbl_mobile_qr.setPixmap(qr_pixmap(self._mobile_url(), 180))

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

        if self.cloud_auth_failed:
            box = QGroupBox("Ollama cloud sign-in required")
            v = QVBoxLayout(box)
            intro = QLabel("Your cloud model returned <b>401 Unauthorized</b>, so the "
                           "assistant is using the local model instead. To use cloud "
                           "models:")
            intro.setWordWrap(True)
            v.addWidget(intro)
            step1 = QLabel('1. In a terminal, run <code>ollama signin</code> — it opens '
                           'a browser where you log in with your Ollama account.')
            step1.setWordWrap(True)
            v.addWidget(step1)
            step2 = QLabel("2. Save these settings — the app will retry the cloud model.")
            step2.setWordWrap(True)
            v.addWidget(step2)
            layout.addWidget(box)
        elif self.settings.use_cloud_models:
            hint = QLabel("Cloud models are enabled. Sign in once with "
                          "<code>ollama signin</code> in a terminal to use them.")
            hint.setWordWrap(True)
            layout.addWidget(hint)

        self.lbl_status = QLabel("Run a check to see current status.")
        layout.addWidget(self.lbl_status)
        layout.addStretch(1)
        self._add_page("Dependencies", page)

    # ------------------------------------------------------------------ save

    def _save(self) -> None:
        s = self.settings
        s.update({
            "general": {
                "start_with_windows": self.chk_start_with_windows.isChecked(),
                "show_floating_widget": self.chk_show_widget.isChecked(),
                "theme": self.cmb_theme.currentText(),
                "agent_name": self.cmb_agent_name.currentText().strip() or "Luna",
                "user_name": self.ed_user_name.text().strip(),
            },
            "character": {
                "engine": self.cmb_char_engine.currentData() or "procedural",
                "live2d_model": self.cmb_l2d_model.currentData() or "",
                "preset": self.cmb_character.currentData() or "luna",
                "enabled": self.chk_char_enabled.isChecked(),
                "scale": round(self.sld_char_scale.value() / 100.0, 2),
                "lip_sync_gain": round(self.sld_lip_sync.value() / 100.0, 2),
            },
            "voice_input": {
                "microphone": self.cmb_mic.currentText() if self.cmb_mic.currentText() != "Default" else None,
                "stt_engine": self.cmb_stt.currentText(),
                "whisper_model": self.cmb_whisper.currentText(),
                "language": self.cmb_lang.currentData(),
                "cpu_threads": self.spin_threads.value(),
                "vad_sensitivity": self.spin_sensitivity.value(),
                "silence_duration": self.spin_silence.value(),
                "minimum_speech_duration": self.spin_min_speech.value(),
                "maximum_recording_duration": self.spin_max_rec.value(),
            },
            "voice_output": {
                "speaker": self.cmb_speaker.currentText() if self.cmb_speaker.currentText() != "Default" else None,
                "tts_engine": self.cmb_tts.currentText(),
                "kokoro_voice": self.cmb_kokoro_voice.currentText(),
                "piper_voice": self.cmb_piper_voice.currentText(),
                "speed": self.spin_speed.value(),
                "volume": self.spin_volume.value(),
            },
            "llm": {
                "host": self.cmb_host.currentText(),
                "connectivity": self.cmb_connectivity.currentData() or "hybrid",
                "provider": self.cmb_llm_provider.currentData() or "ollama",
                "provider_model": self.cmb_provider_model.currentText().strip(),
                "local_model": self.cmb_local.currentText(),
                "cloud_model": self.cmb_cloud.currentText(),
                "use_cloud_models": (self.cmb_connectivity.currentData() or "hybrid") != "offline",
                "context_size": self.spin_ctx.value(),
                "temperature": self.spin_temp.value(),
                "tools_enabled": self.chk_tools.isChecked(),
                "fallback_order": [
                    self.lst_fallback.item(i).data(Qt.ItemDataRole.UserRole)
                    for i in range(self.lst_fallback.count())
                ],
            },
            "hotkeys": {
                "push_to_talk": self.ed_ptt.text().split("+"),
                "auto_stop": self.ed_auto.text().split("+"),
            },
            "wakeword": {
                "enabled": self.chk_wake.isChecked(),
                "engine": self.cmb_wake_engine.currentData() or "whisper",
                "threshold": round(self.spin_wake_threshold.value(), 2),
            },
            "mobile": {
                "enabled": self.chk_mobile.isChecked(),
                "port": self.spin_mobile_port.value(),
                "token": self.ed_mobile_token.text().strip(),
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
        provider = self.cmb_llm_provider.currentData() or "ollama"
        # Persist every provider's key, not just the selected one, so a user
        # can configure several backends and switch without retyping.
        if provider != "ollama" and self._current_llm_provider == provider:
            self._provider_keys[provider] = self.ed_provider_key.text().strip()
        model = self.cmb_provider_model.currentText().strip()
        self._provider_selected[provider] = model
        if provider != "ollama" and model:
            s.remember_recent_model(provider, model)
        for pid, key in self._provider_keys.items():
            s.set_api_key(pid, key)
        for pid, models in self._fetched_models.items():
            if models:
                s.set_provider_models(pid, models)
        self.accept()
