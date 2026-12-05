"""Tests for the QR pairing dialog (offscreen; no camera or display needed)."""

import pytest

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtWidgets import QApplication  # noqa: E402

URL = "ws://192.168.1.10:8765?token=abc123"


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def test_dialog_renders_qr_and_url(qapp):
    from ui.pair_dialog import PairPhoneDialog

    dlg = PairPhoneDialog(URL)
    try:
        pixmap = dlg.qr_label.pixmap()
        assert not pixmap.isNull()
        # A QR code is square; the label must not stretch it.
        assert pixmap.width() == pixmap.height()
        assert pixmap.width() >= 200
        assert dlg.url_label.text() == URL
    finally:
        dlg.deleteLater()


def test_copy_button_puts_the_link_on_the_clipboard(qapp):
    from ui.pair_dialog import PairPhoneDialog

    dlg = PairPhoneDialog(URL)
    try:
        dlg._copy()
        assert QApplication.clipboard().text() == URL
        assert "copied" in dlg.status.text().lower()
    finally:
        dlg.deleteLater()


def test_qr_pixmap_is_black_on_white(qapp):
    from ui.pair_dialog import qr_pixmap

    image = qr_pixmap(URL).toImage()
    corner = image.pixelColor(0, 0)
    # The quiet zone must be light even in the app's dark theme.
    assert corner.red() > 200 and corner.green() > 200 and corner.blue() > 200
    colors = set()
    for x in range(0, image.width(), 8):
        for y in range(0, image.height(), 8):
            colors.add(image.pixelColor(x, y).rgb())
    assert len(colors) >= 2                      # both modules and background


def test_empty_url_is_rejected(qapp):
    from ui.pair_dialog import PairPhoneDialog

    with pytest.raises(ValueError):
        PairPhoneDialog("   ")


def test_tray_exposes_pair_phone_action(qapp):
    from ui.system_tray import SystemTray

    tray = SystemTray(None)
    try:
        labels = [action.text() for action in tray.menu.actions()]
        assert any("Pair Phone" in label for label in labels)
    finally:
        tray.hide()


def test_pair_action_explains_when_bridge_is_off(tmp_path):
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    from app.config import Settings

    notes = []
    app = SimpleNamespace(
        settings=Settings(path=tmp_path / "config.json"),
        mobile_bridge=None,
        _notify=lambda title, message: notes.append((title, message)),
    )
    app._open_pair_dialog = MethodType(
        VoiceAgentApplication._open_pair_dialog, app)
    app._open_pair_dialog()
    assert notes and "mobile.enabled" in notes[-1][1]

    app.settings.update({"mobile": {"enabled": True}})
    app._open_pair_dialog()
    assert notes[-1][0] == "Pair a phone"
    assert "not running" in notes[-1][1]


def test_pair_action_opens_dialog_with_bridge_url(monkeypatch):
    from types import MethodType, SimpleNamespace

    from app.application import VoiceAgentApplication
    import ui.pair_dialog

    shown = []

    class FakeDialog:
        def __init__(self, url, parent=None):
            shown.append(url)

        def exec(self):
            return 0

    monkeypatch.setattr(ui.pair_dialog, "PairPhoneDialog", FakeDialog)
    monkeypatch.setattr("app.application.PairPhoneDialog", FakeDialog)

    app = SimpleNamespace(
        settings=SimpleNamespace(get=lambda key, default=None: None),
        mobile_bridge=SimpleNamespace(running=True,
                                      connection_url=lambda: URL),
        _notify=lambda title, message: None,
    )
    app._open_pair_dialog = MethodType(
        VoiceAgentApplication._open_pair_dialog, app)
    app._open_pair_dialog()
    assert shown == [URL]
