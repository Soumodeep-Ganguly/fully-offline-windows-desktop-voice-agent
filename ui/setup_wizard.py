"""Setup dialogs: the every-startup Setup Check and the first-run wizard."""

from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QProgressBar, QPushButton, QStackedWidget, QVBoxLayout,
    QWidget,
)

from app.config import AGENT_NAME_SUGGESTIONS
from setup.dependency_checks import DependencyStatus


# ---------------------------------------------------------------- check UI


class SetupCheckDialog(QDialog):
    """Shown at every startup: lists component statuses with check marks.

    Result codes: ``Accepted`` (1) = Install Missing, ``Rejected`` (0) =
    Skip, ``EXIT_CODE`` (2) = Exit (the caller must shut the app down).
    """

    EXIT_CODE = 2

    def __init__(self, statuses: list[DependencyStatus], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LocalVoiceAgent — Setup Check")
        self.resize(520, 520)

        layout = QVBoxLayout(self)
        title = QLabel("LocalVoiceAgent Setup Check")
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(title)
        layout.addWidget(QLabel("Checking required components..."))

        self.list = QListWidget()
        layout.addWidget(self.list)
        self._populate(statuses)

        missing = [s for s in statuses if not s.present]
        self.summary = QLabel(
            f"Missing components: {len(missing)}"
            if missing else "All components ready."
        )
        layout.addWidget(self.summary)

        buttons = QHBoxLayout()
        self.btn_install = QPushButton("Install Missing")
        self.btn_install.setEnabled(bool(missing))
        self.btn_skip = QPushButton("Skip")
        self.btn_exit = QPushButton("Exit")
        buttons.addWidget(self.btn_install)
        buttons.addWidget(self.btn_skip)
        buttons.addWidget(self.btn_exit)
        layout.addLayout(buttons)

        self.btn_install.clicked.connect(self.accept)
        self.btn_skip.clicked.connect(self.reject)
        self.btn_exit.clicked.connect(lambda: self.done(self.EXIT_CODE))

    def _populate(self, statuses: list[DependencyStatus]) -> None:
        self.list.clear()
        for status in statuses:
            icon = "\u2713" if status.present else "\u2717"
            text = f"{icon}  {status.name}"
            if status.version:
                text += f"  ({status.version})"
            item = QListWidgetItem(text)
            item.setForeground(Qt.GlobalColor.green if status.present else Qt.GlobalColor.red)
            self.list.addItem(item)
            item.setToolTip(status.message or status.name)


# ------------------------------------------------------------- prompt dialog


class YesNoDialog(QDialog):
    """Per-dependency Yes/No prompt with purpose, category and Internet info."""

    def __init__(self, name: str, purpose: str, detail: str, optional: bool,
                 parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Missing dependency")
        self.result_yes = False
        self.resize(460, 220)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"<b>Required component missing:</b> {name}"))
        purpose_label = QLabel(purpose)
        purpose_label.setWordWrap(True)
        layout.addWidget(purpose_label)
        detail_label = QLabel(detail)
        detail_label.setWordWrap(True)
        detail_label.setStyleSheet("color: #94a3b8;")
        layout.addWidget(detail_label)

        buttons = QHBoxLayout()
        yes = QPushButton("YES")
        no = QPushButton("NO")
        yes.clicked.connect(self._yes)
        no.clicked.connect(self._no)
        buttons.addWidget(yes)
        buttons.addWidget(no)
        layout.addLayout(buttons)
        yes.setFocus()

    def _yes(self) -> None:
        self.result_yes = True
        self.accept()

    def _no(self) -> None:
        self.result_yes = False
        self.accept()


class ProgressDialog(QDialog):
    """Modal progress shown while installing a dependency / pulling a model.

    The bar runs in indeterminate (animated) mode until a real percentage
    arrives, so long downloads always show visible activity instead of
    looking stuck.
    """

    def __init__(self, title: str, worker: callable, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(460, 140)
        layout = QVBoxLayout(self)
        self.label = QLabel("Working...")
        layout.addWidget(self.label)
        # Range 0..0 = busy indicator: animates until a real percent arrives.
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        layout.addWidget(self.bar)
        self.worker = worker
        self._thread = _ProgressThread(worker)
        self._thread.progress.connect(self._on_progress)
        self._thread.error.connect(self._on_error)
        self._thread.finished.connect(self.accept)

    def _on_progress(self, percent: float, message: str) -> None:
        self.label.setText(f"{message} ({percent:.0f}%)" if percent else message)
        if percent and percent > 0:
            # Real progress known — switch to a determinate bar.
            self.bar.setRange(0, 100)
            self.bar.setValue(int(percent))
        else:
            # Percentage unknown (e.g. no content-length) — keep animating.
            self.bar.setRange(0, 0)

    def _on_error(self, message: str) -> None:
        self.label.setText(f"<span style='color:#ef4444'>Failed: {message}</span>")

    def start(self) -> None:
        self._thread.start()
        super().exec()


class _ProgressThread(QThread):
    progress = Signal(float, str)
    error = Signal(str)

    def __init__(self, worker) -> None:
        super().__init__()
        self._worker = worker

    def run(self) -> None:
        try:
            self._worker(lambda p, m: self.progress.emit(float(p), str(m)))
        except Exception as exc:  # noqa: BLE001
            self.error.emit(str(exc))
        finally:
            self.progress.emit(100.0, "Done")


# ------------------------------------------------------------ first-run UI


class FirstRunWizard(QDialog):
    """First-run setup wizard (welcome -> checks -> tests -> finish)."""

    def __init__(self, services, parent=None) -> None:
        super().__init__(parent)
        self.services = services  # provides test_mic/test_stt/test_tts callbacks
        self.setWindowTitle("LocalVoiceAgent — First-run Setup")
        self.resize(560, 420)

        layout = QVBoxLayout(self)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        self._build_steps()
        self.stack.setCurrentIndex(0)

        buttons = QHBoxLayout()
        self.btn_back = QPushButton("Back")
        self.btn_next = QPushButton("Next")
        self.btn_finish = QPushButton("Finish")
        self.btn_back.clicked.connect(self._back)
        self.btn_next.clicked.connect(self._next)
        self.btn_finish.clicked.connect(self.accept)
        buttons.addWidget(self.btn_back)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_next)
        buttons.addWidget(self.btn_finish)
        layout.addLayout(buttons)
        self._update_buttons()

    def _add_page(self, title: str, body: str) -> None:
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(QLabel(f"<b>{title}</b>"))
        label = QLabel(body)
        label.setWordWrap(True)
        v.addWidget(label)
        v.addStretch(1)
        self.stack.addWidget(page)
        self._step_titles.append(title)

    def _add_name_pages(self) -> None:
        """Ask what to call the assistant and what it should call the user.
        Values are exposed via ``agent_name`` / ``user_name`` after the
        wizard finishes (the caller persists them to settings)."""
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(QLabel("<b>Name your assistant</b>"))
        label = QLabel("What should we call your local voice agent? "
                       "Pick a suggestion like Luna, Jarvis or Friday — or "
                       "type your own name.")
        label.setWordWrap(True)
        v.addWidget(label)
        self.cmb_agent_name = QComboBox()
        self.cmb_agent_name.setEditable(True)
        self.cmb_agent_name.addItems(AGENT_NAME_SUGGESTIONS)
        self.cmb_agent_name.setCurrentText("Luna")
        v.addWidget(self.cmb_agent_name)
        v.addStretch(1)
        self.stack.addWidget(page)
        self._step_titles.append("Name your assistant")

        page2 = QWidget()
        v2 = QVBoxLayout(page2)
        v2.addWidget(QLabel("<b>What should the model call you?</b>"))
        label2 = QLabel("Enter your name (or whatever the assistant should "
                        "call you). Leave it blank to skip.")
        label2.setWordWrap(True)
        v2.addWidget(label2)
        self.ed_user_name = QLineEdit()
        self.ed_user_name.setPlaceholderText("e.g. Alex")
        v2.addWidget(self.ed_user_name)
        v2.addStretch(1)
        self.stack.addWidget(page2)
        self._step_titles.append("Your name")

    # ------------------------------------------------------------ properties

    @property
    def agent_name(self) -> str:
        return self.cmb_agent_name.currentText().strip() or "Luna"

    @property
    def user_name(self) -> str:
        return self.ed_user_name.text().strip()

    def _build_steps(self) -> None:
        self._step_titles: list[str] = []
        self._add_page("Welcome",
                       "LocalVoiceAgent runs fully offline on this computer.\n"
                       "This wizard will set up speech recognition, text-to-speech, "
                       "the local AI models, and your voice hotkeys.")
        self._add_name_pages()
        self._add_page("Hardware detection",
                       "This wizard detects your CPU and RAM and applies "
                       "conservative CPU-only settings automatically.")
        self._add_page("Ollama detection",
                       "Ollama provides the local AI models. The wizard checks "
                       "that it is running on http://127.0.0.1:11434.")
        self._add_page("AI model detection",
                       "A local model (e.g. qwen3.5:4b) runs fully offline. "
                       "When the internet is available and cloud models are "
                       "enabled, an Ollama cloud model is used automatically "
                       "instead — the local model stays as the offline "
                       "fallback.")
        self._add_page("Audio device detection",
                       "Your microphone and speaker are detected so voice input "
                       "and output work.")
        self._add_page("STT setup",
                       "Whisper (small, quantized) converts your speech to text "
                       "locally on the CPU.")
        self._add_page("VAD setup",
                       "Silero VAD detects when you start and stop speaking so "
                       "recordings end automatically after about 800 ms of silence.")
        self._add_page("TTS setup",
                       "Kokoro reads responses aloud. Piper is an optional "
                       "alternative.")
        self._add_page("Hotkey setup",
                       "CTRL+WINDOWS = push-to-talk. "
                       "CTRL+WINDOWS+SPACE = auto-stop listening mode.")
        self._add_page("Test microphone",
                       "The next steps let you test microphone input, speech "
                       "recognition, and voice output.")
        self._idx_test_mic = self.stack.count() - 1
        self._add_page("Test speech recognition",
                       "Press Next to record a short sample and have it "
                       "transcribed.")
        self._idx_test_stt = self.stack.count() - 1
        self._add_page("Test TTS",
                       "Press Next to hear the assistant speak a test sentence.")
        self._idx_test_tts = self.stack.count() - 1
        self._add_page("Finish",
                       "You're all set. The assistant will appear as a small "
                       "floating circle. Hold CTRL+WINDOWS and speak, or press "
                       "CTRL+WINDOWS+SPACE for automatic speech-end detection.")

    def _back(self) -> None:
        if self.stack.currentIndex() > 0:
            self.stack.setCurrentIndex(self.stack.currentIndex() - 1)
            self._update_buttons()

    def _next(self) -> None:
        index = self.stack.currentIndex()
        if index == self._idx_test_mic and self.services.test_mic:
            self.services.test_mic()
        if index == self._idx_test_stt and self.services.test_stt:
            self.services.test_stt()
        if index == self._idx_test_tts and self.services.test_tts:
            self.services.test_tts()
        if index < self.stack.count() - 1:
            self.stack.setCurrentIndex(index + 1)
            self._update_buttons()
        else:
            self.accept()

    def _update_buttons(self) -> None:
        index = self.stack.currentIndex()
        last = index == self.stack.count() - 1
        self.btn_back.setEnabled(index > 0)
        self.btn_next.setVisible(not last)
        self.btn_finish.setVisible(last)
