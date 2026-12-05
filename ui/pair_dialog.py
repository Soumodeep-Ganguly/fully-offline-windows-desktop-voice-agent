"""Pairing dialog: shows a QR code the phone scans to connect.

The QR holds the full bridge URL including the token, so pairing is a single
scan — no typing a 24-character secret. The code is always drawn black on
white: scanners struggle with inverted codes on dark themes.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
)

from net.qr import encode


def qr_pixmap(text: str, target: int = 260, border: int = 4) -> QPixmap:
    """Render ``text`` as a crisp QR pixmap (integer module scaling)."""
    code = encode(text)
    modules = code.size + 2 * border
    image = QImage(modules, modules, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    for row, bits in enumerate(code.matrix):
        for col, dark in enumerate(bits):
            if dark:
                image.setPixel(col + border, row + border, QColor("black").rgb())
    scale = max(1, target // modules)
    return QPixmap.fromImage(
        image.scaled(modules * scale, modules * scale,
                     Qt.AspectRatioMode.KeepAspectRatio,
                     Qt.TransformationMode.FastTransformation))


class PairPhoneDialog(QDialog):
    """The URL plus its QR code, with a copy button."""

    def __init__(self, url: str, parent=None) -> None:
        super().__init__(parent)
        url = (url or "").strip()
        if not url:
            raise ValueError("a bridge URL is required for pairing")
        self.url = url
        self.setWindowTitle("LocalVoiceAgent — Pair a phone")
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        self.qr_label = QLabel()
        self.qr_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.qr_label.setPixmap(qr_pixmap(url))
        self.qr_label.setToolTip("Scan this with the Luna Remote app")
        layout.addWidget(self.qr_label)

        hint = QLabel("Open Luna Remote on your phone and scan this code. "
                      "Both devices must be on the same Wi-Fi network.")
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)

        self.url_label = QLabel(url)
        self.url_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.url_label.setWordWrap(True)
        self.url_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.url_label)

        self.status = QLabel("")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        self.btn_copy = QPushButton("Copy link")
        self.btn_copy.clicked.connect(self._copy)
        self.btn_close = QPushButton("Close")
        self.btn_close.clicked.connect(self.accept)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_copy)
        buttons.addWidget(self.btn_close)
        layout.addLayout(buttons)

        self.resize(360, 460)

    def _copy(self) -> None:
        QApplication.clipboard().setText(self.url)
        self.status.setText("Link copied to the clipboard.")
