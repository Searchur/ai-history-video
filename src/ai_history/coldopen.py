"""Music-independent cold open: first frame = cover, gentle visual zoom, smooth flash cut.

Supports arbitrary target resolution, frame rate (e.g. 60fps production / 30fps test), and HDR10/SDR.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from .assets import ffmpeg_bin
from .config import RenderSpec
from .encoding import video_enc_flags, video_filter_flags

COLD_OPEN_SECONDS = 3.0


def build_cold_open(
    cover: Path,
    spec: RenderSpec,
    out: Path,
    *,
    codec: str = "auto",
    duration: float = COLD_OPEN_SECONDS,
) -> tuple[Path, float]:
    """Render a clean silent cover intro clip matching `spec` (resolution, fps, HDR10/SDR, codec)."""
    ff = ffmpeg_bin()
    w, h, fps = spec.w, spec.h, spec.fps
    base = Image.open(cover).convert("RGB").resize((w, h), Image.LANCZOS)
    n = max(1, int(round(duration * fps)))
    cmd = [
        ff, "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        *video_filter_flags(spec),
        *video_enc_flags(codec, spec),
        str(out),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for k in range(n):
        t = k / fps
        u = t / duration
        # Smooth documentary push-in (1.00x -> 1.035x) with subtle luminance swell into cut
        ease = u * u * (3.0 - 2.0 * u)
        sc = 1.0 + 0.035 * ease
        im = base.resize((int(w * sc), int(h * sc)), Image.LANCZOS)
        x0, y0 = (im.width - w) // 2, (im.height - h) // 2
        im = ImageEnhance.Brightness(im.crop((x0, y0, x0 + w, y0 + h))).enhance(1.0 + 0.08 * ease)
        a = np.asarray(im, float)
        white = max(0.0, (t - (duration - 0.16)) / 0.16) * 0.55
        a = a * (1.0 - white) + 255.0 * white
        p.stdin.write(np.clip(a, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg coldopen encode failed ({p.returncode})")

    actual_dur = n / fps
    print(f"Cold open: {out} ({actual_dur:.2f}s @ {w}x{h} {fps}fps {'HDR10' if spec.hdr else 'SDR'})")
    return out, actual_dur
