"""Offline asset manifest, integrity checks, and FFmpeg binary resolution."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from .config import CHAR_DIR, CLAUDE_DIR, DATA_DIR, FONTS_DIR, IMG_DIR
from .fonts import REQUIRED_FONT_FILES

REQUIRED_DATA_FILES = (
    "milestones.csv",
    "builds_on.csv",
    "quotes.csv",
    "openai_math_families.json",
)

OPTIONAL_CHARACTER_SPRITES = (
    "chatgpt_awaken.png",
    "chatgpt_vortex.png",
    "deepseek_dive.png",
    "deepseek_strike.png",
    "gemini_think.png",
    "gemini_star.png",
    "claude_open.png",
    "claude_riemann.png",
)


def ffmpeg_bin() -> str:
    """Resolve system `ffmpeg`, falling back seamlessly to `imageio-ffmpeg` bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise FileNotFoundError(
            "FFmpeg not found on PATH and imageio-ffmpeg fallback unavailable. "
            "Install ffmpeg or run `uv sync`."
        ) from exc


def required_era_images() -> list[str]:
    from .graphics import ERAS

    return [name for _, _, name, _, _, _ in ERAS]


def required_beat_images() -> list[str]:
    from .timeline import BEATS

    seen: list[str] = []
    for bt in BEATS:
        img = bt.get("image")
        if not img:
            continue
        for part in img.split("|"):
            if part not in seen:
                seen.append(part)
    return seen


def required_all_images() -> list[str]:
    seen: list[str] = []
    for name in [*required_era_images(), *required_beat_images()]:
        if name not in seen:
            seen.append(name)
    return seen


def _verify_image(path: Path) -> str | None:
    if not path.exists():
        return "missing"
    try:
        with Image.open(path) as im:
            im.verify()
        return None
    except Exception as exc:
        return f"invalid ({exc})"


def _verify_font(path: Path) -> str | None:
    if not path.exists():
        return "missing"
    if path.stat().st_size < 1024:
        return "invalid (file too small)"
    magic = path.read_bytes()[:4]
    if magic not in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf"):
        return f"invalid font header ({magic!r})"
    return None


def audit_assets() -> dict:
    """Verify that all data, bundled font, and historical/paper image assets exist locally,
    and report optional custom AI character sprite status in `assets/characters/`."""
    missing_data = [f for f in REQUIRED_DATA_FILES if not (DATA_DIR / f).exists()]

    font_issues = {}
    for fname in REQUIRED_FONT_FILES:
        err = _verify_font(FONTS_DIR / fname)
        if err:
            font_issues[fname] = err

    char_present = [f for f in OPTIONAL_CHARACTER_SPRITES if (CHAR_DIR / f).exists()]
    char_issues = {}
    for name in char_present:
        error = _verify_image(CHAR_DIR / name)
        if error:
            char_issues[name] = error

    era_imgs = required_era_images()
    beat_imgs = required_beat_images()
    all_imgs = required_all_images()

    image_issues = {}
    for rel in all_imgs:
        err = _verify_image(IMG_DIR / rel)
        if err:
            image_issues[rel] = err

    return {
        "data_total": len(REQUIRED_DATA_FILES),
        "data_missing": missing_data,
        "fonts_total": len(REQUIRED_FONT_FILES),
        "font_issues": font_issues,
        "char_total": len(OPTIONAL_CHARACTER_SPRITES),
        "char_issues": char_issues,
        "char_present": len(char_present),
        "era_total": len(era_imgs),
        "beat_img_total": len(beat_imgs),
        "images_total": len(all_imgs),
        "image_issues": image_issues,
        "ok": not missing_data and not font_issues and not image_issues and not char_issues,
    }
