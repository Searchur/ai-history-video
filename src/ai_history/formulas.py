"""Background mathematical formulas drifting behind each AI era."""

from __future__ import annotations

import unicodedata
from functools import lru_cache

import cairo
import numpy as np

from .config import MATH_FONT, RenderSpec, smooth
from .timeline import DURATION, OVERVIEW, story_vec

FORMULAS = [
    (1943.95, "y = H(Σ w_i x_i − θ)"),
    (1957.5, "V(s) = max_a [ r + γ V(s′) ]"),
    (1958.55, "w ← w + η (y − ŷ) x"),
    (1986.78, "∂L/∂w = ∂L/∂y · ∂y/∂w"),
    (1992.3, "δ = r + γ V(s′) − V(s)"),
    (1997.9, "c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t"),
    (1998.9, "(f ∗ g)[n] = Σ_k f[k] g[n − k]"),
    (2012.75, "θ ← θ − η ∇L(θ)"),
    (2014.45, "E[log D(x)] + E[log(1 − D(G(z)))]"),
    (2015.9, "y = F(x) + x"),
    (2017.45, "softmax(QK^T / √d_k) V"),
    (2020.41, "L(N) = (N_c / N)^{0.076}"),
    (2020.5, "x_t = √α̅_t x_0 + √(1 − α̅_t) ε"),
    (2022.93, "E[r(x, y)] − β KL(π ‖ π_0)"),
    (2025.06, "Â_i = (r_i − mean r) / std r"),
    (2026.39, "∂u/∂t + (u·∇)u = −∇p + νΔu"),
    (2026.819, "3-SAT ∈ DTIME(2^{o(n)})"),
    (2026.830, "F_{μν} = ∂_μ A_ν − ∂_ν A_μ + [A_μ, A_ν]"),
    (2026.886, "ζ(½ + it) = 0   (0 < Re s < 1)"),
    (2026.966, "rank E(ℚ) = ord_{s=1} L(E, s)"),
]
FORMULA_LIFE = 11.0


@lru_cache(None)
def formula_times() -> list[float]:
    n_pts = max(10000, int(DURATION * 200) + 1)
    ts = np.linspace(0.0, DURATION + 10.0, n_pts)
    ys = np.maximum.accumulate(story_vec(ts))
    return [float(ts[min(int(np.searchsorted(ys, y)), len(ts) - 1)]) for y, _ in FORMULAS]


def draw_math(ctx: cairo.Context, src: str, x: float, y: float, size: float, draw: bool = True) -> float:
    """Minimal math typesetting: _x / _{..} subscripts and ^x / ^{..} superscripts."""
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch in "_^" and i + 1 < n:
            if src[i + 1] == "{":
                j = src.index("}", i + 2)
                tok = src[i + 2 : j]
                i = j + 1
            else:
                tok = src[i + 1]
                i += 2
            ctx.set_font_size(size * 0.62)
            if draw:
                ctx.move_to(x, y + (0.22 * size if ch == "_" else -0.42 * size))
                ctx.show_text(tok)
            x += ctx.text_extents(tok).x_advance
            ctx.set_font_size(size)
            continue
        if i + 1 < n and unicodedata.category(src[i + 1]) == "Mn":
            ch = src[i : i + 2]
            i += 1
        ctx.set_font_size(size)
        if draw:
            ctx.move_to(x, y)
            ctx.show_text(ch)
        x += ctx.text_extents(ch).x_advance if ch != " " else size * 0.28
        i += 1
    return x


def draw_formulas(ctx: cairo.Context, t: float, ov: float, spec: RenderSpec) -> None:
    slots = spec.layout["formula_slots"]
    W = spec.logical_w
    for i, ((_, fml), t0) in enumerate(zip(FORMULAS, formula_times())):
        age = t - t0
        if not (0 <= age < FORMULA_LIFE) or t >= OVERVIEW[0]:
            continue
        a = float(smooth(age / 1.2)) * (1 - float(smooth((age - FORMULA_LIFE + 1.5) / 1.5))) * (1 - ov)
        x, y, size = slots[i % len(slots)]
        ctx.select_font_face(MATH_FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(size)
        ctx.set_source_rgba(0.96, 0.88, 0.7, 0.11 * a)
        wd = draw_math(ctx, fml, 0, y, size, draw=False)
        x = min(x, W - 40 - wd - 5 * FORMULA_LIFE)
        draw_math(ctx, fml, x + 5 * age, y, size)
