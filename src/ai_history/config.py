"""Project paths, resolution specs (4K / 1080p / 720p), cross-platform fonts, and colour helpers."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
IMG_DIR = ASSETS_DIR / "images"
CLAUDE_DIR = ASSETS_DIR / "claude_chan"
COVER_DIR = ASSETS_DIR / "cover"
OUTPUT_DIR = ROOT / "output"

# Cross-platform font configuration (Windows / macOS / Linux)
if sys.platform == "win32":
    SERIF = "STSong"
    LATIN = "Times New Roman"
    MATH_FONT = "Cambria Math"
elif sys.platform == "darwin":
    SERIF = "Songti SC"
    LATIN = "Times New Roman"
    MATH_FONT = "STIX Two Math"
else:
    SERIF = "Noto Serif CJK SC"
    LATIN = "DejaVu Serif"
    MATH_FONT = "STIX Two Math"


@dataclass(frozen=True)
class RenderSpec:
    """Target output geometry. All layout math operates in logical 1080p coordinates,
    while Cairo vector drawing, glow text, math formulas, viz surfaces, and portraits
    are rasterized natively at `scale` (2.0 = native 4K 3840x2160)."""

    orient: str = "landscape"  # "landscape" | "portrait"
    res: str = "4k"  # "4k" | "1080p" | "720p"
    fps: int = 30
    show_claude: bool = True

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
                y_top=0.53,
                y_base=0.83,
                y_top_ov=0.22,
                y_base_ov=0.68,
                clock_y=150,
                photo=(26, 220, 460, 330),
                faction_y=(582, 630),
                closing=(480, 148, 43),
                closing_panel=True,
                formula_slots=[(640, 220, 44), (900, 350, 40), (660, 480, 38)],
                claude_box=(1430, 215, 455, 605),
            )
        return dict(
            x_left=70.0,
            x_left_ov=70.0,
            x_head=0.64,
            y_top=0.43,
            y_base=0.78,
            y_top_ov=0.26,
            y_base_ov=0.72,
            clock_y=250,
            photo=(26, 300, 470, 380),
            faction_y=(712, 760),
            closing=(60, 310, 58),
            closing_panel=False,
            formula_slots=[(70, 1738, 52), (430, 1822, 48), (110, 1898, 44)],
            claude_box=(595, 300, 455, 605),
        )


WIN = dict(x=36, y=96, w=510, title_y=150, viz_y=176, viz_s=360, desc_y=596)

PAL = {
    "mono": dict(top="#0a0a0a", bot="#141414", glow="#ddd8ce", cream="#dcd7cd", core="#f3f0ea", plate="#cfcac0"),
    "warm": dict(top="#0b0907", bot="#15110c", glow="#f6d99c", cream="#efe3c6", core="#fff4d8", plate="#efe3c6"),
    "cold": dict(top="#07090c", bot="#0d1117", glow="#9fb6d0", cream="#c9d3df", core="#e6edf6", plate="#c9d3df"),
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
    for d in (DATA_DIR, IMG_DIR, CLAUDE_DIR, COVER_DIR, OUTPUT_DIR):
        os.makedirs(d, exist_ok=True)
