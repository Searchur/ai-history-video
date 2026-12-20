"""Project paths, resolution/HDR specs (Bilibili 4K60 HDR10 & 720p30 test), bundled fonts, and colour helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
CHAR_DIR = ASSETS_DIR / "characters"
IMG_DIR = ASSETS_DIR / "images"
CLAUDE_DIR = ASSETS_DIR / "claude_chan"
COVER_DIR = ASSETS_DIR / "cover"
OUTPUT_DIR = ROOT / "output"

# Unified offline bundled fonts in assets/fonts/ (all SIL OFL 1.1; loaded in-process by fonts.py)
SERIF = "Noto Serif SC"
LATIN = "STIX Two Text"
MATH_FONT = "STIX Two Math"

# Bilibili 4K 60fps HDR10 (HDR真彩) technical parameters
HDR_PEAK_NITS = 400
HDR_MASTER_DISPLAY = "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1)"
HDR_MAX_CLL = "400,120"
BILIBILI_VBV_MAXRATE_KBPS = 45000  # Safely under Bilibili's 60 Mbps ceiling
BILIBILI_VBV_BUFSIZE_KBPS = 60000
BILIBILI_AUDIO_RATE = "48000"
BILIBILI_AUDIO_CHANNELS = "2"

# Render profiles: production (Bilibili 4K 60fps HDR10) vs quick test preview (720p 30fps SDR)
PROFILES = {
    "release": {
        "res": "4k",
        "fps": 60,
        "hdr": True,
        "codec": "x265",
        "audio_bitrate": "320k",
        "default_name": "ai_history_4k60_hdr",
    },
    "test": {
        "res": "720p",
        "fps": 30,
        "hdr": False,
        "codec": "x264",
        "audio_bitrate": "192k",
        "default_name": "ai_history_test_720p30",
    },
}


@dataclass(frozen=True)
class RenderSpec:
    """Target output geometry & dynamic range. All layout math operates in logical 1080p coordinates,
    while Cairo vector drawing, glow text, math formulas, viz surfaces, and portraits
    are rasterized natively at `scale` (2.0 = native 4K 3840x2160)."""

    orient: str = "landscape"  # "landscape" | "portrait"
    res: str = "4k"  # "4k" | "1080p" | "720p"
    fps: int = 60
    hdr: bool = True  # True: Rec.2100 PQ 10-bit HDR10 (Bilibili HDR真彩); False: Rec.709 8-bit SDR
    show_claude: bool = True

    @classmethod
    def from_profile(
        cls,
        profile: str = "release",
        *,
        orient: str = "landscape",
        res: str | None = None,
        fps: int | None = None,
        hdr: bool | None = None,
        show_claude: bool = True,
    ) -> "RenderSpec":
        p = PROFILES[profile]
        return cls(
            orient=orient,
            res=p["res"] if res is None else res,
            fps=p["fps"] if fps is None else fps,
            hdr=p["hdr"] if hdr is None else hdr,
            show_claude=show_claude,
        )

    @property
    def scale(self) -> float:
        return {"4k": 2.0, "1080p": 1.0, "720p": 2.0 / 3.0}[self.res]

    @property
    def logical_w(self) -> int:
        return 1920 if self.orient == "landscape" else 1080

    @property
    def logical_h(self) -> int:
        return 1080 if self.orient == "landscape" else 1920

    @property
    def w(self) -> int:
        return int(round(self.logical_w * self.scale))

    @property
    def h(self) -> int:
        return int(round(self.logical_h * self.scale))

    @property
    def layout(self) -> dict:
        if self.orient == "landscape":
            return dict(
                x_left=600.0,
                x_left_ov=90.0,
                x_head=0.72,
                y_top=0.58,
                y_base=0.82,
                y_top_ov=0.22,
                y_base_ov=0.68,
                clock_y=132,
                photo=(26, 220, 460, 330),
                faction_y=(582, 630),
                closing=(360, 114, 43),
                closing_panel=False,
                formula_slots=[(640, 220, 44), (900, 350, 40), (660, 480, 38)],
                claude_box=(1430, 215, 455, 605),
            )
        return dict(
            x_left=70.0,
            x_left_ov=70.0,
            x_head=0.64,
            y_top=0.645,
            y_base=0.78,
            y_top_ov=0.43,
            y_base_ov=0.72,
            clock_y=141,
            photo=(26, 300, 470, 380),
            faction_y=(712, 760),
            closing=(60, 238, 58),
            closing_panel=False,
            formula_slots=[(70, 1738, 52), (430, 1822, 48), (110, 1898, 44)],
            claude_box=(595, 300, 455, 605),
        )


WIN = dict(x=36, y=96, w=510, title_y=150, viz_y=176, viz_s=360, desc_y=596)

PAL = {
    "mono": dict(top="#101a21", bot="#101316", glow="#ddd8ce", cream="#f5eddc", core="#f3f0ea", plate="#cfcac0"),
    "warm": dict(top="#102632", bot="#100f19", glow="#f6d99c", cream="#f7ebd5", core="#fff4d8", plate="#9dd6dc"),
    "cold": dict(top="#09121e", bot="#101c2b", glow="#9fb6d0", cream="#c9d3df", core="#e6edf6", plate="#c9d3df"),
}
COLD_HEX = "#9fb3c8"
GOLD_HEX = "#f2c14e"


def hx(c: str) -> np.ndarray:
    return np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)], dtype=float) / 255.0


def mix(a, b, k):
    return a * (1 - k) + b * k


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ease_in(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x


def ensure_dirs() -> None:
    for d in (DATA_DIR, FONTS_DIR, CHAR_DIR, IMG_DIR, CLAUDE_DIR, COVER_DIR, OUTPUT_DIR):
        os.makedirs(d, exist_ok=True)
