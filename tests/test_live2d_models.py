"""Tests for Live2D model discovery/validation/import and widget wiring."""

import json

import pytest

from pathlib import Path

from setup.live2d_models import (
    Live2DModelInfo, default_motion_group, find_entry_file, import_all,
    import_model, installed_models, sanitize_model_name, scan_folder,
    validate_model,
)


# ------------------------------------------------------------- fixtures


def make_model_pack(root: Path, name: str = "hiyori", *,
                    version: int = 3, textures=("texture_00.png",),
                    expressions=("smile", "angry"),
                    motions=("Idle", "Tap")) -> Path:
    """Create a synthetic-but-valid Cubism 3+ model pack."""
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "model.moc3").write_bytes(
        b"MOC3" + bytes([version]) + b"\0" * 16)
    for tex in textures:
        tex_path = folder / tex
        tex_path.parent.mkdir(parents=True, exist_ok=True)
        tex_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    refs = {
        "Moc": "model.moc3",
        "Textures": list(textures),
    }
    if motions:
        refs["Motions"] = {g: [{"File": f"{g}_1.motion3.json"}]
                           for g in motions}
    entry = {
        "Version": 3,
        "FileReferences": refs,
    }
    if expressions:
        entry["FileReferences"]["Expressions"] = [
            {"Name": n, "File": f"{n}.exp3.json"} for n in expressions]
        for n in expressions:
            (folder / f"{n}.exp3.json").write_text("{}", encoding="utf-8")
    (folder / f"{name}.model3.json").write_text(
        json.dumps(entry), encoding="utf-8")
    return folder


@pytest.fixture()
def pack_root(tmp_path):
    make_model_pack(tmp_path, "alpha")
    make_model_pack(tmp_path, "beta", motions=())
    return tmp_path


# ------------------------------------------------------------ validation


def test_validate_accepts_valid_pack(pack_root):
    entry = find_entry_file(pack_root / "alpha")
    assert entry is not None
    info = validate_model(entry)
    assert info is not None
    assert info.name == "alpha"
    assert info.moc3_version == 3
    assert info.expressions == ["smile", "angry"]
    assert sorted(info.motion_groups) == ["Idle", "Tap"]


def test_validate_rejects_missing_moc3(tmp_path):
    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "x.model3.json").write_text(
        json.dumps({"FileReferences": {"Moc": "gone.moc3",
                                       "Textures": []}}), encoding="utf-8")
    assert validate_model(folder / "x.model3.json") is None


def test_validate_rejects_bad_moc3_header(tmp_path):
    folder = make_model_pack(tmp_path, "badhead")
    (folder / "model.moc3").write_bytes(b"NOPE\0\0\0\0\0")
    entry = find_entry_file(folder)
    assert validate_model(entry) is None


def test_validate_rejects_broken_json(tmp_path):
    folder = tmp_path / "junk"
    folder.mkdir()
    (folder / "junk.model3.json").write_text("{not json", encoding="utf-8")
    assert validate_model(folder / "junk.model3.json") is None


def test_validate_rejects_missing_texture(tmp_path):
    folder = tmp_path / "notex"
    folder.mkdir()
    (folder / "m.moc3").write_bytes(b"MOC3\3" + b"\0" * 8)
    (folder / "m.model3.json").write_text(
        json.dumps({"FileReferences": {"Moc": "m.moc3",
                                       "Textures": ["missing.png"]}}),
        encoding="utf-8")
    assert validate_model(folder / "m.model3.json") is None


def test_find_entry_supports_nested_runtime_folder(tmp_path):
    """Real packs often nest runtime files one level down (runtime/)."""
    folder = tmp_path / "packed"
    runtime = folder / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "inner.moc3").write_bytes(b"MOC3\3" + b"\0" * 16)
    (runtime / "tex.png").write_bytes(b"\x89PNG")
    (runtime / "inner.model3.json").write_text(
        json.dumps({"FileReferences": {"Moc": "inner.moc3",
                                       "Textures": ["tex.png"]}}),
        encoding="utf-8")
    entry = find_entry_file(folder)
    assert entry is not None and entry.name == "inner.model3.json"


def test_scan_names_models_by_pack_folder_not_runtime_dir(tmp_path):
    """Regression: packs with a nested runtime/ folder must be named after
    the pack folder, otherwise all of them collide on the name 'runtime'."""
    for pack in ("haru_ja", "hiyori_free"):
        runtime = tmp_path / pack / "runtime"
        runtime.mkdir(parents=True)
        (runtime / f"{pack}.moc3").write_bytes(b"MOC3\3" + b"\0" * 16)
        (runtime / "t.png").write_bytes(b"\x89PNG")
        (runtime / f"{pack}.model3.json").write_text(
            json.dumps({"FileReferences": {"Moc": f"{pack}.moc3",
                                           "Textures": ["t.png"]}}),
            encoding="utf-8")
    found = scan_folder(tmp_path)
    assert set(found) == {"haru_ja", "hiyori_free"}


# ------------------------------------------------------- scan and import


def test_scan_folder_lists_valid_models_only(pack_root):
    found = scan_folder(pack_root)
    assert set(found) == {"alpha", "beta"}
    # beta has no motion groups at all — must still be usable
    assert found["beta"].motion_groups == []


def test_import_model_copies_pack(pack_root, tmp_path):
    info = scan_folder(pack_root)["alpha"]
    dest_root = tmp_path / "models" / "live2d"
    dest_root.mkdir(parents=True)
    entry = import_model(info, dest_root)
    assert entry is not None and entry.exists()
    assert (dest_root / "alpha" / "model.moc3").exists()


def test_import_model_skips_existing(pack_root, tmp_path):
    dest_root = tmp_path / "models" / "live2d"
    dest_root.mkdir(parents=True)
    info = scan_folder(pack_root)["alpha"]
    assert import_model(info, dest_root) is not None
    assert import_model(info, dest_root) is None   # already there


def test_import_model_rolls_back_on_failure(tmp_path, monkeypatch):
    folder = make_model_pack(tmp_path, "doomed")
    entry = find_entry_file(folder)
    dest_root = tmp_path / "models" / "live2d"
    dest_root.mkdir(parents=True)

    def broken_validate(_entry):
        return None     # simulate post-copy validation failure

    monkeypatch.setattr("setup.live2d_models.validate_model", broken_validate)
    assert import_model(entry, dest_root) is None
    assert not (dest_root / "doomed").exists()     # rolled back


def test_import_all_dedupes_across_sources(tmp_path):
    src_a = tmp_path / "srcA"
    src_b = tmp_path / "srcB"
    make_model_pack(src_a, "shared")
    make_model_pack(src_a, "only_a")
    make_model_pack(src_b, "shared")               # same name, other folder
    make_model_pack(src_b, "only_b")
    dest = tmp_path / "models"
    imported = import_all([src_a, src_b], dest)
    assert sorted(imported) == ["only_a", "only_b", "shared"]
    names = set(installed_models(dest))
    assert names == {"shared", "only_a", "only_b"}


def test_installed_models_empty_when_none(tmp_path):
    assert installed_models(tmp_path / "models") == {}


# ------------------------------------------------------------- helpers


def test_default_motion_group_prefers_idle():
    info = Live2DModelInfo(name="x", entry_path=Path("x.model3.json"),
                           motion_groups=["Tap", "Idle", "Flick"])
    assert default_motion_group(info) == "Idle"
    info.motion_groups = ["TapBody"]
    assert default_motion_group(info) is None


def test_sanitize_model_name():
    assert sanitize_model_name("Haru (Pro)/v2") == "Haru__Pro__v2"
    assert sanitize_model_name("") == "model"


# ------------------------------------------- real sample packs (optional)


def test_repo_sample_models_are_valid():
    """The official Live2D samples shipped in <repo>/live2d must all pass
    static validation (skipped when the folder isn't present)."""
    root = Path(__file__).resolve().parent.parent / "live2d"
    if not root.is_dir():
        pytest.skip("repo live2d samples not present")
    found = scan_folder(root)
    assert len(found) >= 10          # 16 packs shipped
    assert any(k.startswith("haru") for k in found)
    assert all(i.moc3_version is not None for i in found.values())


def test_repo_samples_have_idle_or_single_motion_group():
    root = Path(__file__).resolve().parent.parent / "live2d"
    if not root.is_dir():
        pytest.skip("repo live2d samples not present")
    found = scan_folder(root)
    with_idle = [i for i in found.values() if default_motion_group(i)]
    assert len(with_idle) >= 5       # ambient animation available broadly


# --------------------------------------------------- widget and factory


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_live2d_widget_interface_parity(qapp, tmp_path):
    """The GL widget must expose the same surface as CharacterWidget
    (constructing it must not require showing a window / GL context)."""
    pytest.importorskip("live2d.v3")
    from app.config import Settings
    from PySide6.QtCore import Qt
    from ui.live2d_widget import Live2DCharacterWidget

    w = Live2DCharacterWidget(Settings(path=tmp_path / "c.json"),
                              island=None,
                              model_path="whatever.model3.json",
                              preset_id="haru")
    assert w.preset_id == "haru"
    assert w.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    # These must not raise before the GL context exists.
    w.set_state("SPEAKING")
    w.set_mouth_level(0.7)
    w.apply_scale()
    w.follow_island(type("P", (), {"x": lambda s: 10, "y": lambda s: 20})())
    assert w.preset["style"] == "live2d"
    # Model switching is not supported in-place by design.
    assert w.set_preset("other") is False


class _FakeLive2D:
    last_instance = None

    def __init__(self, settings=None, island=None, model_path="",
                 preset_id="", on_load_failed=None):
        self.settings = settings
        self.island = island
        self.model_path = model_path
        self.preset_id = preset_id
        self.on_load_failed = on_load_failed
        _FakeLive2D.last_instance = self


class _ProceduralStub:
    def __init__(self, settings=None, island=None):
        self.settings = settings
        self.island = island


def _make_app_harness(tmp_path):
    import types

    from app.config import Settings

    return types.SimpleNamespace(
        settings=Settings(path=tmp_path / "config.json"),
        dirs={"models": tmp_path / "models"},
        widget=None,
        background=True,
        character=None,
        _on_live2d_load_failed=lambda: None,
    )


def test_factory_prefers_procedural_by_default(qapp, tmp_path, monkeypatch):
    from app.application import VoiceAgentApplication

    h = _make_app_harness(tmp_path)
    h.character = _ProceduralStub()
    monkeypatch.setattr("ui.character_widget.CharacterWidget",
                        _ProceduralStub, raising=False)
    widget = VoiceAgentApplication._create_character(h)
    assert isinstance(widget, _ProceduralStub)


def test_factory_falls_back_when_no_models(qapp, tmp_path, monkeypatch):
    from app.application import VoiceAgentApplication

    h = _make_app_harness(tmp_path)
    h.character = None
    h.settings.set("character.engine", "live2d")
    monkeypatch.setattr("setup.live2d_models.repo_model_sources",
                        lambda: [])          # nothing to auto-import
    monkeypatch.setattr("ui.character_widget.CharacterWidget",
                        _ProceduralStub, raising=False)
    widget = VoiceAgentApplication._create_character(h)
    assert isinstance(widget, _ProceduralStub)


def test_factory_uses_live2d_when_available(qapp, tmp_path, monkeypatch):
    from pathlib import Path as _P

    from app.application import VoiceAgentApplication

    h = _make_app_harness(tmp_path)
    h.settings.set("character.engine", "live2d")
    h.settings.set("character.live2d_model", "")
    fake_info = type("Info", (), {})()
    fake_info.name = "haru"
    fake_info.entry_path = _P("haru/haru.model3.json")
    fake_info.label = "Haru"
    monkeypatch.setattr("setup.live2d_models.installed_models",
                        lambda models_dir: {"haru": fake_info})
    monkeypatch.setattr("ui.live2d_widget.Live2DCharacterWidget",
                        _FakeLive2D)

    widget = VoiceAgentApplication._create_character(h)
    assert isinstance(widget, _FakeLive2D)
    assert widget.preset_id == "haru"
    assert str(widget.model_path) == str(fake_info.entry_path)
    # The resolved model name was persisted back to settings.
    assert h.settings.get("character.live2d_model") == "haru"


def test_settings_dialog_engine_controls(qapp, tmp_path):
    from app.config import Settings
    from ui.settings import SettingsDialog

    dlg = SettingsDialog(Settings(path=tmp_path / "config.json"))
    assert dlg.cmb_char_engine.currentData() == "procedural"
    idx = dlg.cmb_char_engine.findData("live2d")
    assert idx >= 0                       # engine toggle exists
    assert dlg.cmb_l2d_model.count() >= 1  # placeholder or scanned entries
    assert hasattr(dlg, "btn_import_l2d")

    dlg.cmb_char_engine.setCurrentIndex(idx)
    dlg._save()
    saved = Settings(path=tmp_path / "config.json")
    assert saved.get("character.engine") == "live2d"


def test_validate_rejects_moc3_newer_than_core(tmp_path):
    """A too-new moc3 would crash the native Cubism Core (uncatchable) —
    validation must reject the pack before it ever reaches the renderer."""
    folder = make_model_pack(tmp_path, "future", version=9)
    entry = find_entry_file(folder)
    assert validate_model(entry) is None
    # Versions at or below the supported ceiling stay accepted.
    folder_ok = make_model_pack(tmp_path, "current", version=5)
    assert validate_model(find_entry_file(folder_ok)) is not None


def test_repo_scan_excludes_unsupported_versions_only():
    root = Path(__file__).resolve().parent.parent / "live2d"
    if not root.is_dir():
        pytest.skip("repo live2d samples not present")
    found = scan_folder(root)
    assert all(i.moc3_version <= 5 for i in found.values())
    assert len(found) >= 12          # most of the 16 shipped packs remain
