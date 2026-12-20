"""Offline asset manifest, integrity checks, and FFmpeg binary resolution."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from .config import CLAUDE_DIR, DATA_DIR, IMG_DIR

REQUIRED_DATA_FILES = (
    "milestones.csv",
    "builds_on.csv",
    "quotes.csv",
    "openai_math_families.json",
)

REQUIRED_CLAUDE_POSES = ("ponder", "breakthrough", "riemann")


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


def audit_assets() -> dict:
    """Verify that all data, portrait, and historical/paper image assets exist locally."""
    missing_data = [f for f in REQUIRED_DATA_FILES if not (DATA_DIR / f).exists()]

    claude_issues = {}
    for pose in REQUIRED_CLAUDE_POSES:
        err = _verify_image(CLAUDE_DIR / f"claude_{pose}.jpg")
        if err:
            claude_issues[f"claude_{pose}.jpg"] = err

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
        "claude_total": len(REQUIRED_CLAUDE_POSES),
        "claude_issues": claude_issues,
        "era_total": len(era_imgs),
        "beat_img_total": len(beat_imgs),
        "images_total": len(all_imgs),
        "image_issues": image_issues,
        "ok": not missing_data and not claude_issues and not image_issues,
    }
