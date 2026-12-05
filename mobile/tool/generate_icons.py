"""Regenerate the Luna Remote launcher icon and splash logo.

Run from the `mobile/` directory with Pillow available (the desktop venv has it):

    ../.venv/Scripts/python.exe tool/generate_icons.py

Everything is drawn at 4x and downsampled, so the icon stays crisp at every
density. Outputs live in android/app/src/main/res and are checked in; rerun this
only when the artwork changes.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "android" / "app" / "src" / "main" / "res"

BACKGROUND = (36, 31, 82)  # #241F52, also used for the launch background
MOON = (217, 194, 242)  # #D9C2F2
WAVE = (140, 245, 212)  # #8CF5D4

SUPERSAMPLE = 4
BASE = 1024  # design canvas, scaled for each output size


def _crescent(draw: ImageDraw.ImageDraw, cx: float, cy: float, radius: float, scale: float) -> None:
    """Moon: a filled disc with a second disc bitten out of its upper right."""
    r = radius * scale
    draw.ellipse((cx * scale - r, cy * scale - r, cx * scale + r, cy * scale + r), fill=MOON)

    cut_r = r * 0.94
    cut_x = (cx + radius * 0.52) * scale
    cut_y = (cy - radius * 0.28) * scale
    draw.ellipse((cut_x - cut_r, cut_y - cut_r, cut_x + cut_r, cut_y + cut_r), fill=(0, 0, 0, 0))


def _emblem(scale: float) -> tuple[Image.Image, Image.Image]:
    """Return (full_bleed_icon, transparent_logo) drawn at the given scale."""
    size = int(BASE * scale)
    logo = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(logo)

    _crescent(draw, cx=470, cy=360, radius=192, scale=scale)

    # Five rounded waveform bars, tallest in the middle.
    heights = (124, 192, 258, 192, 124)
    bar_w = 64
    gap = 38
    span = len(heights) * bar_w + (len(heights) - 1) * gap
    x = 512 - span / 2
    for h in heights:
        top = 712 - h / 2
        draw.rounded_rectangle(
            (
                x * scale,
                top * scale,
                (x + bar_w) * scale,
                (top + h) * scale,
            ),
            radius=(bar_w / 2) * scale,
            fill=WAVE,
        )
        x += bar_w + gap

    icon = Image.new("RGBA", (size, size), BACKGROUND + (255,))
    icon.alpha_composite(logo)
    return icon, logo


def _save(image: Image.Image, size: int, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.resize((size, size), Image.LANCZOS).save(path)
    print(f"wrote {path.relative_to(ROOT)} ({size}x{size})")


def main() -> None:
    icon_hd, logo_hd = _emblem(SUPERSAMPLE * 2)  # 2x design canvas for downsampling
    logo_1x = logo_hd.resize((BASE, BASE), Image.LANCZOS)
    icon_1x = icon_hd.resize((BASE, BASE), Image.LANCZOS)

    # Legacy launcher icons (48dp base).
    for density, px in (
        ("mdpi", 48),
        ("hdpi", 72),
        ("xhdpi", 96),
        ("xxhdpi", 144),
        ("xxxhdpi", 192),
    ):
        _save(icon_1x, px, RES / f"mipmap-{density}" / "ic_launcher.png")

    # Adaptive icon foreground: the 108dp canvas where only the middle 72dp is
    # guaranteed visible, so the artwork sits on a transparent, padded canvas.
    for density, px in (
        ("mdpi", 108),
        ("hdpi", 162),
        ("xhdpi", 216),
        ("xxhdpi", 324),
        ("xxxhdpi", 432),
    ):
        foreground = Image.new("RGBA", (108 * SUPERSAMPLE, 108 * SUPERSAMPLE), (0, 0, 0, 0))
        scaled = logo_1x.resize((72 * SUPERSAMPLE, 72 * SUPERSAMPLE), Image.LANCZOS)
        offset = (18 * SUPERSAMPLE, 18 * SUPERSAMPLE)
        foreground.alpha_composite(scaled, offset)
        _save(foreground, px, RES / f"drawable-{density}" / "ic_launcher_foreground.png")

    # Splash logo: the emblem alone, centered on the launch background colour.
    _save(logo_1x, 384, RES / "drawable-nodpi" / "launch_logo.png")


if __name__ == "__main__":
    main()
