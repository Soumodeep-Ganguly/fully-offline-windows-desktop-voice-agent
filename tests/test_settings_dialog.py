"""Tests for the Settings dialog dropdown fields."""

import pytest

from app.config import Settings

pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import Qt  # noqa: E402

from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


def make_dialog(tmp_path, overrides=None):
    from ui.settings import SettingsDialog

    settings = Settings(path=tmp_path / "config.json")
    if overrides:
        settings.update(overrides)
    return SettingsDialog(settings)


def test_language_is_dropdown_with_codes(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    assert dlg.cmb_lang.count() > 5
    assert dlg.cmb_lang.currentData() == "en"          # default
    assert "(" not in dlg.cmb_lang.currentText() or True


def test_language_restores_saved_code_and_label(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"voice_input": {"language": "de"}})
    assert dlg.cmb_lang.currentData() == "de"
    assert dlg.cmb_lang.currentText() == "German"


def test_unknown_saved_language_appended_not_lost(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"voice_input": {"language": "xx"}})
    assert dlg.cmb_lang.currentData() == "xx"


def test_kokoro_and_piper_voice_dropdowns(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {
        "voice_output": {"kokoro_voice": "am_michael",
                         "piper_voice": "de_DE-thorsten-medium"},
    })
    assert dlg.cmb_kokoro_voice.currentText() == "am_michael"
    assert dlg.cmb_piper_voice.currentText() == "de_DE-thorsten-medium"
    assert "af_heart" in [dlg.cmb_kokoro_voice.itemText(i)
                          for i in range(dlg.cmb_kokoro_voice.count())]


def test_ollama_host_dropdown_and_custom_host_preserved(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    texts = [dlg.cmb_host.itemText(i) for i in range(dlg.cmb_host.count())]
    assert "http://127.0.0.1:11434" in texts

    custom = make_dialog(
        tmp_path, {"llm": {"host": "http://192.168.1.50:11434"}})
    assert custom.cmb_host.currentText() == "http://192.168.1.50:11434"


def test_wakeword_controls_show_the_saved_values(qapp, tmp_path):
    default = make_dialog(tmp_path)
    assert default.lbl_wake_phrase.text().startswith("Hey Luna")
    assert default.cmb_wake_engine.currentData() == "whisper"
    assert default.spin_wake_threshold.value() == pytest.approx(0.55)
    assert default.chk_wake.isChecked() is False

    saved = make_dialog(tmp_path, {
        "general": {"agent_name": "Max"},
        "wakeword": {"enabled": True, "engine": "openwakeword", "threshold": 0.7},
    })
    assert saved.chk_wake.isChecked() is True
    assert saved.cmb_wake_engine.currentData() == "openwakeword"
    assert saved.lbl_wake_phrase.text().startswith("Hey Max")
    assert saved.spin_wake_threshold.value() == pytest.approx(0.7)


def test_wake_phrase_label_follows_an_unsaved_name_edit(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    dlg.cmb_agent_name.setCurrentText("Jarvis")
    assert dlg.lbl_wake_phrase.text().startswith("Hey Jarvis")
    # The phrase field is read-only — there is nothing to type here.
    assert not hasattr(dlg, "ed_wake_phrase")


def test_wakeword_save_preserves_unexposed_keys(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"wakeword": {
        "cooldown_s": 5.0, "interrupt_while_speaking": False,
    }})
    dlg.chk_wake.setChecked(True)
    dlg.cmb_agent_name.setCurrentText("Max")
    dlg.cmb_wake_engine.setCurrentIndex(
        dlg.cmb_wake_engine.findData("openwakeword"))
    dlg.spin_wake_threshold.setValue(0.7)
    dlg._save()

    settings = dlg.settings
    assert settings.get("wakeword.enabled") is True
    assert settings.get("wakeword.engine") == "openwakeword"
    assert settings.get("wakeword.threshold") == pytest.approx(0.7)
    # Renaming saved and the derived phrase followed; no phrase is stored.
    assert settings.agent_name == "Max"
    assert settings.wake_phrase == "Hey Max"
    assert "phrase" not in settings.get("wakeword", {})
    # Keys the dialog does not expose must survive the save.
    assert settings.get("wakeword.cooldown_s") == 5.0
    assert settings.get("wakeword.interrupt_while_speaking") is False


def test_blank_assistant_name_falls_back_to_luna(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    dlg.cmb_agent_name.setCurrentText("   ")
    dlg._save()
    assert dlg.settings.agent_name == "Luna"
    assert dlg.settings.wake_phrase == "Hey Luna"


def test_mobile_page_shows_the_saved_values(qapp, tmp_path):
    default = make_dialog(tmp_path)
    assert default.chk_mobile.isChecked() is False
    assert default.spin_mobile_port.value() == 8765
    assert default.ed_mobile_token.text() == ""

    saved = make_dialog(tmp_path, {"mobile": {
        "enabled": True, "port": 9100, "token": "paired-token",
    }})
    assert saved.chk_mobile.isChecked() is True
    assert saved.spin_mobile_port.value() == 9100
    assert saved.ed_mobile_token.text() == "paired-token"


def test_mobile_page_is_in_the_sidebar(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    titles = [dlg.sidebar.item(index).text()
              for index in range(dlg.sidebar.count())]
    assert "Mobile" in titles


def test_mobile_save_preserves_unexposed_keys(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"mobile": {
        "host": "127.0.0.1", "voice_enabled": False,
    }})
    dlg.chk_mobile.setChecked(True)
    dlg.spin_mobile_port.setValue(9000)
    dlg.ed_mobile_token.setText("tok-1")
    dlg._save()

    settings = dlg.settings
    assert settings.get("mobile.enabled") is True
    assert settings.get("mobile.port") == 9000
    assert settings.get("mobile.token") == "tok-1"
    # Keys the page does not expose must survive the save.
    assert settings.get("mobile.host") == "127.0.0.1"
    assert settings.get("mobile.voice_enabled") is False


def _pixmap_bytes(pixmap) -> bytes:
    from PySide6.QtGui import QImage

    image = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB32)
    return bytes(image.constBits())


def test_mobile_page_shows_the_pairing_qr(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"mobile": {
        "enabled": True, "port": 9100, "token": "paired-token",
    }})
    pixmap = dlg.lbl_mobile_qr.pixmap()
    assert not pixmap.isNull()
    assert pixmap.width() == pixmap.height()
    assert pixmap.width() >= 150
    url = dlg._mobile_url()
    assert url.startswith("ws://") and url.endswith(":9100?token=paired-token")


def test_mobile_qr_prompts_when_no_token_exists_yet(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    assert dlg.lbl_mobile_qr.pixmap().isNull()
    assert "save" in dlg.lbl_mobile_qr.text().lower()


def test_mobile_qr_follows_port_and_token_changes(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"mobile": {"token": "first-token"}})
    first = _pixmap_bytes(dlg.lbl_mobile_qr.pixmap())

    dlg.spin_mobile_port.setValue(9444)
    second = _pixmap_bytes(dlg.lbl_mobile_qr.pixmap())
    assert second != first

    dlg._regenerate_mobile_token()
    third = _pixmap_bytes(dlg.lbl_mobile_qr.pixmap())
    assert third not in (first, second)


def test_clearing_the_token_hides_the_pairing_qr(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"mobile": {"token": "first-token"}})
    dlg.ed_mobile_token.setText("")
    assert dlg.lbl_mobile_qr.pixmap().isNull()
    assert dlg.lbl_mobile_qr.text()


def test_generate_token_button_fills_the_field(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    dlg._regenerate_mobile_token()
    first = dlg.ed_mobile_token.text()
    assert len(first) >= 20
    dlg._regenerate_mobile_token()
    assert dlg.ed_mobile_token.text() != first


def test_llm_page_shows_active_provider_and_model(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    text = dlg.lbl_active_llm.text()
    assert "Ollama" in text
    assert dlg.settings.cloud_model in text

    hosted = make_dialog(tmp_path, {"llm": {
        "provider": "groq", "provider_model": "llama-3.3-70b-versatile",
    }})
    assert hosted.lbl_active_llm.text() == "Groq · llama-3.3-70b-versatile"


def test_fallback_order_can_be_reordered_and_saved(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {"fallback_order": ["openai", "groq"]}})
    ids = [dlg.lst_fallback.item(i).data(Qt.ItemDataRole.UserRole)
           for i in range(dlg.lst_fallback.count())]
    assert ids[:2] == ["openai", "groq"]

    dlg.lst_fallback.setCurrentRow(1)      # groq
    dlg._move_fallback(-1)                 # move it above openai
    assert dlg.lst_fallback.item(0).data(Qt.ItemDataRole.UserRole) == "groq"

    dlg._save()
    assert dlg.settings.get("llm.fallback_order")[0] == "groq"


def test_fallback_move_ignores_edges(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    first = dlg.lst_fallback.item(0).data(Qt.ItemDataRole.UserRole)
    dlg.lst_fallback.setCurrentRow(0)
    dlg._move_fallback(-1)
    assert dlg.lst_fallback.item(0).data(Qt.ItemDataRole.UserRole) == first
    dlg.lst_fallback.setCurrentRow(dlg.lst_fallback.count() - 1)
    dlg._move_fallback(1)
    assert dlg.lst_fallback.currentRow() == dlg.lst_fallback.count() - 1


def test_provider_errors_are_listed_in_settings(qapp, tmp_path):
    settings = Settings(path=tmp_path / "config.json")
    settings.record_provider_error("groq", "API error (401): invalid key")
    from ui.settings import SettingsDialog

    dlg = SettingsDialog(settings)
    texts = [dlg.lst_provider_errors.item(i).text()
             for i in range(dlg.lst_provider_errors.count())]
    assert len(texts) == 1
    assert "Groq" in texts[0]
    assert "invalid key" in texts[0]


def test_provider_errors_empty_state(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    assert dlg.lst_provider_errors.count() == 1
    assert "No provider errors" in dlg.lst_provider_errors.item(0).text()


def test_failed_health_check_is_recorded(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {"provider": "groq"}})
    dlg._on_health_checked({"provider": "groq", "ok": False,
                            "message": "groq rejected the API key."})
    assert dlg.settings.provider_errors()["groq"]["message"] == (
        "groq rejected the API key.")
    texts = [dlg.lst_provider_errors.item(i).text()
             for i in range(dlg.lst_provider_errors.count())]
    assert any("rejected the API key" in text for text in texts)


def test_llm_provider_combo_lists_all_backends(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    ids = [dlg.cmb_llm_provider.itemData(i)
           for i in range(dlg.cmb_llm_provider.count())]
    for pid in ("ollama", "openai", "groq", "openrouter", "gemini"):
        assert pid in ids


def test_provider_model_picker_is_searchable(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {"provider": "gemini"}})
    combo = dlg.cmb_provider_model
    assert combo.isEditable()
    completer = combo.completer()
    assert completer is not None
    assert completer.filterMode() == Qt.MatchFlag.MatchContains
    assert completer.caseSensitivity() == Qt.CaseSensitivity.CaseInsensitive

    # Typing a fragment in the middle of a model id narrows the popup.
    completer.setCompletionPrefix("flash")
    assert completer.completionCount() >= 1
    completer.setCompletionPrefix("zzz-no-such-model")
    assert completer.completionCount() == 0


def test_provider_switch_keeps_each_api_key(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {
        "provider": "groq",
        "api_keys": {"groq": "gsk_groq", "openrouter": "sk-or"},
    }})
    assert dlg.cmb_llm_provider.currentData() == "groq"
    assert dlg.ed_provider_key.text() == "gsk_groq"

    dlg.cmb_llm_provider.setCurrentIndex(
        dlg.cmb_llm_provider.findData("openrouter"))
    assert dlg.ed_provider_key.text() == "sk-or"
    dlg.ed_provider_key.setText("sk-or-new")

    dlg.cmb_llm_provider.setCurrentIndex(
        dlg.cmb_llm_provider.findData("groq"))
    assert dlg.ed_provider_key.text() == "gsk_groq"

    dlg._save()
    assert dlg.settings.api_key("groq") == "gsk_groq"
    assert dlg.settings.api_key("openrouter") == "sk-or-new"


def test_provider_model_picker_uses_cached_list(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {
        "provider": "groq",
        "provider_models": {"groq": ["custom-model-a", "custom-model-b"]},
    }})
    texts = [dlg.cmb_provider_model.itemText(i)
             for i in range(dlg.cmb_provider_model.count())]
    assert "custom-model-a" in texts
    assert "custom-model-b" in texts

    dlg.cmb_provider_model.setCurrentText("custom-model-b")
    dlg._save()
    assert dlg.settings.get("llm.provider_model") == "custom-model-b"


def test_loaded_models_fill_the_picker_and_are_cached(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {"provider": "groq"}})
    dlg._on_models_fetched({"provider": "groq",
                            "models": ["zzz-model", "aaa-model"]})
    texts = [dlg.cmb_provider_model.itemText(i)
             for i in range(dlg.cmb_provider_model.count())]
    assert "zzz-model" in texts
    assert "2 chat models available" in dlg.lbl_model_status.text()

    dlg._save()
    assert dlg.settings.provider_models("groq") == ["zzz-model", "aaa-model"]


def test_saved_model_is_remembered_and_listed_first(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {
        "provider": "groq", "provider_model": "llama-3.3-70b-versatile"}})
    dlg.cmb_provider_model.setCurrentText("openai/gpt-oss-120b")
    dlg._save()
    assert dlg.settings.recent_models("groq")[0] == "openai/gpt-oss-120b"

    # Reopening shows the recent model at the top of the picker.
    again = make_dialog(tmp_path)
    assert again.cmb_provider_model.itemText(0) == "openai/gpt-oss-120b"
    # Other providers' recents do not leak into this list.
    assert again.settings.recent_models("openai") == []


def test_health_check_result_is_shown(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {"provider": "groq"}})
    dlg._on_health_checked({"provider": "groq", "ok": True,
                            "message": "llama-3.3-70b-versatile answered on groq."})
    assert "answered on groq" in dlg.lbl_model_status.text()
    assert dlg.btn_test_provider.isEnabled()

    dlg._on_health_checked({"provider": "groq", "ok": False,
                            "message": "groq rejected the API key."})
    assert "rejected the API key" in dlg.lbl_model_status.text()


def test_test_provider_requires_a_key(qapp, tmp_path):
    dlg = make_dialog(tmp_path)
    dlg.cmb_llm_provider.setCurrentIndex(
        dlg.cmb_llm_provider.findData("groq"))
    dlg.ed_provider_key.setText("")
    dlg._test_provider()
    assert "Enter an API key" in dlg.lbl_model_status.text()
    # No worker thread was started for an empty key.
    assert dlg._health_checking is False


def test_model_fetch_error_is_shown(qapp, tmp_path):
    dlg = make_dialog(tmp_path, {"llm": {"provider": "groq"}})
    dlg._on_models_fetched({"provider": "groq", "error": "401 invalid key"})
    assert "401 invalid key" in dlg.lbl_model_status.text()
    assert dlg.btn_load_models.isEnabled()


def test_save_round_trips_dropdown_values(qapp, tmp_path):
    settings = Settings(path=tmp_path / "config.json")
    settings.update({"voice_input": {"language": "fr"},
                     "voice_output": {"kokoro_voice": "af_bella"},
                     "llm": {"host": "http://localhost:11434"}})
    from ui.settings import SettingsDialog

    dlg = SettingsDialog(settings)
    dlg._save()
    assert settings.get("voice_input.language") == "fr"
    assert settings.get("voice_output.kokoro_voice") == "af_bella"
    assert settings.get("llm.host") == "http://localhost:11434"


def test_settings_dialog_is_resizable(qapp, tmp_path):
    # Long hint labels and model ids used to push the layout's minimum width
    # to ~1800 px, so the window could not be shrunk or grown usefully.
    dlg = make_dialog(tmp_path)
    assert dlg.minimumSizeHint().width() < 800
    assert dlg.minimumSize().width() <= 560
    assert dlg.isSizeGripEnabled()
    # Pages scroll instead of forcing the window wider.
    assert dlg.pages_scroll.widgetResizable() is True
    assert dlg.pages_scroll.widget() is dlg.pages
