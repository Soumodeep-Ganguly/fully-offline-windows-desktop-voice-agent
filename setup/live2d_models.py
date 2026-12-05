"""Live2D model discovery, validation and import.

Models live under ``<models_dir>/live2d/<name>/`` with a Cubism 3+
``*.model3.json`` entry file plus its ``.moc3``/textures. Everything here is
static file logic — no OpenGL — so it is unit-testable without a GPU or the
live2d-py library installed.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from utils.logging import get_logger

log = get_logger("live2d")

# moc3 header: "MOC3" magic + 1 version byte. Versions map to Cubism
# releases. The bundled Cubism Core is 5.x — loading a NEWER moc3 crashes
# natively (an uncatchable access violation), so packs above
# MAX_SUPPORTED_MOC3_VERSION are rejected during validation instead.
MOC3_MAGIC = b"MOC3"
MAX_SUPPORTED_MOC3_VERSION = 5
_KNOWN_MOC3_VERSIONS = {1, 2, 3, 4, 5}


@dataclass
class Live2DModelInfo:
    name: str                      # folder name = display/picker id
    entry_path: Path               # path to *.model3.json
    moc3_version: int | None = None
    expressions: list[str] = field(default_factory=list)
    motion_groups: list[str] = field(default_factory=list)
    has_physics: bool = False

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").replace("-", " ").title()


def live2d_models_dir(models_dir: Path) -> Path:
    return models_dir / "live2d"


def find_entry_file(folder: Path) -> Path | None:
    """The ``*.model3.json`` entry of a model folder (Cubism 3+ only)."""
    if not folder.is_dir():
        return None
    entries = sorted(folder.glob("*.model3.json"))
    if not entries:
        # Some packs nest runtime files one level down (e.g. runtime/).
        for sub in sorted(folder.iterdir()):
            if sub.is_dir():
                entries = sorted(sub.glob("*.model3.json"))
                if entries:
                    break
    return entries[0] if entries else None


def _read_moc3_version(entry: Path) -> int | None:
    try:
        moc = entry.parent / json.loads(
            entry.read_text(encoding="utf-8"))["FileReferences"]["Moc"]
        head = moc.read_bytes()[:5] if moc.exists() else b""
    except Exception:
        return None
    if len(head) == 5 and head[:4] == MOC3_MAGIC:
        return head[4]
    return None


def validate_model(entry_path: Path, name: str | None = None) -> Live2DModelInfo | None:
    """Static validation: JSON parses, moc3 exists with a sane header,
    referenced textures exist. Returns None when unusable.

    ``name`` overrides the model id (the pack folder name); by default the
    entry file's immediate parent folder is used."""
    entry_path = Path(entry_path)
    name = name or entry_path.parent.name
    try:
        data = json.loads(entry_path.read_text(encoding="utf-8"))
        refs = data["FileReferences"]
        moc_rel = refs["Moc"]
        textures = refs.get("Textures") or []
    except Exception as exc:
        log.warning("Live2D model %s rejected: unreadable entry (%s)",
                    entry_path, exc)
        return None

    base = entry_path.parent
    moc_path = base / str(moc_rel)
    if not moc_path.exists():
        log.warning("Live2D model %s rejected: %s missing",
                    name, moc_rel)
        return None
    head = moc_path.read_bytes()[:5]
    if len(head) < 5 or head[:4] != MOC3_MAGIC:
        log.warning("Live2D model %s rejected: bad moc3 header", name)
        return None

    missing_tex = [t for t in textures if not (base / str(t)).exists()]
    if missing_tex:
        log.warning("Live2D model %s rejected: missing textures %s",
                    name, missing_tex)
        return None

    info = Live2DModelInfo(
        name=name,
        entry_path=entry_path,
        moc3_version=head[4],
        has_physics=bool(refs.get("Physics")),
        motion_groups=list((refs.get("Motions") or {}).keys()),
    )
    for exp in refs.get("Expressions") or []:
        if isinstance(exp, dict) and exp.get("Name"):
            info.expressions.append(str(exp["Name"]))
        elif isinstance(exp, str):
            info.expressions.append(Path(exp).stem)

    if head[4] > MAX_SUPPORTED_MOC3_VERSION:
        log.warning("Live2D model %s uses moc3 version %d — newer than "
                    "the bundled Cubism Core supports (max %d). Rejected; "
                    "update live2d-py to enable it.",
                    name, head[4], MAX_SUPPORTED_MOC3_VERSION)
        return None
    return info


def scan_folder(root: Path) -> dict[str, Live2DModelInfo]:
    """Find valid models in ``root`` (one sub-folder per model)."""
    found: dict[str, Live2DModelInfo] = {}
    if not root.is_dir():
        return found
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        entry = find_entry_file(child)
        if entry is None:
            continue
        # Name by the pack folder (child), not the entry's immediate
        # parent — many packs nest their runtime files in runtime/.
        info = validate_model(entry, name=child.name)
        if info is not None:
            found[info.name] = info
    return found


def installed_models(models_dir: Path) -> dict[str, Live2DModelInfo]:
    """Valid models already imported into the app's models directory."""
    return scan_folder(live2d_models_dir(models_dir))


def repo_model_sources() -> list[Path]:
    """Conventional source folders to scan for importable packs (dev tree)."""
    root = Path(__file__).resolve().parent.parent
    candidates = [root / "live2d", root / "models" / "live2d"]
    return [c for c in candidates if c.is_dir()]


def import_model(info_or_entry, dest_root: Path,
                 progress=None, name: str | None = None) -> Path | None:
    """Copy one validated model pack into ``dest_root/<name>/``.

    Returns the installed entry path, or None when skipped/failed. Existing
    installations are left untouched."""
    entry = (info_or_entry.entry_path
             if isinstance(info_or_entry, Live2DModelInfo)
             else Path(info_or_entry))
    if name is None:
        name = getattr(info_or_entry, "name", None) or entry.parent.name
    dest = dest_root / name
    if dest.exists():
        log.info("Live2D model %s already imported — skipping", name)
        return None
    try:
        if progress:
            progress(10.0, f"Copying {name} ...")
        shutil.copytree(entry.parent, dest)
        installed_entry = find_entry_file(dest)
        if installed_entry is None or validate_model(installed_entry) is None:
            raise RuntimeError(f"validation failed after copying {name}")
        if progress:
            progress(100.0, f"Installed {name}")
        return installed_entry
    except Exception as exc:
        log.exception("Live2D import failed for %s", name)
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        if progress:
            progress(0.0, f"Failed: {exc}")
        return None


def import_all(source_dirs: list[Path], models_dir: Path,
               progress=None) -> list[str]:
    """Import every valid model from ``source_dirs`` that isn't installed
    yet. Returns names of newly installed models."""
    dest_root = live2d_models_dir(models_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    imported: list[str] = []
    seen: set[str] = set()
    for source in source_dirs:
        for name, info in scan_folder(source).items():
            if name in seen:
                continue
            seen.add(name)
            if import_model(info, dest_root, progress):
                imported.append(name)
    return imported


def default_motion_group(info: Live2DModelInfo) -> str | None:
    """Pick the idle-ish motion group for ambient animation."""
    for candidate in ("Idle", "IdleBody", "IdleHead"):
        if candidate in info.motion_groups:
            return candidate
    lower = [g for g in info.motion_groups if "idle" in g.lower()]
    return lower[0] if lower else None


def sanitize_model_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:64] or "model"
