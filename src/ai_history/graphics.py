"""4K-native Cairo/NumPy surface utilities, backgrounds, glow text, and Miss Claude portrait compositor."""

from __future__ import annotations

import math
from functools import lru_cache

import cairo
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .config import CLAUDE_DIR, IMG_DIR, LATIN, PAL, SERIF, hx, mix, smooth

# Only holds arrays backing @lru_cache surfaces (bounded constant count).
# Per-frame transient surfaces pass a local `refs` list that is freed immediately after each frame.
_CACHE_REFS: list[np.ndarray] = []


def surf_from(rgb, alpha: np.ndarray, dither: bool = True, refs: list | None = None) -> cairo.ImageSurface:
    """rgb: (3,) or (h,w,3) floats 0..1, alpha: (h,w) 0..1 -> premultiplied ARGB32 Cairo surface."""
    h, w = alpha.shape
    if np.ndim(rgb) == 1:
        rgb = np.broadcast_to(rgb, (h, w, 3))
    a = alpha[..., None]
    pm = np.concatenate([rgb[..., ::-1] * a, a], axis=2) * 255.0
    if dither:
        pm = pm + np.random.default_rng(7).uniform(-0.5, 0.5, pm.shape)
    arr = np.ascontiguousarray(np.clip(np.round(pm), 0, 255).astype(np.uint8))
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, w)
    if stride != w * 4:
        arr = np.ascontiguousarray(np.pad(arr, ((0, 0), (0, stride // 4 - w), (0, 0))))
    (refs if refs is not None else _CACHE_REFS).append(arr)
    return cairo.ImageSurface.create_for_data(memoryview(arr), cairo.FORMAT_ARGB32, w, h, stride)


def surf_alpha(s: cairo.ImageSurface) -> np.ndarray:
    w, h, st = s.get_width(), s.get_height(), s.get_stride()
    return np.ndarray((h, st // 4, 4), np.uint8, s.get_data())[:, :w, 3].astype(float) / 255.0


@lru_cache(maxsize=12)
def background(pal: str, w: int, h: int) -> cairo.ImageSurface:
    """Native-resolution obsidian parchment backdrop with soft mottling, fine dust, and vignette."""
    p = PAL[pal]
    rng = np.random.default_rng(2026)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    v = ys / h
    top_c, bot_c = hx(p["top"]).astype(np.float32), hx(p["bot"]).astype(np.float32)
    img = top_c[None, None] * (1.0 - v[..., None]) + bot_c[None, None] * v[..., None]
    # Soft mottling computed on a compact grid and scaled cleanly
    mh, mw = max(16, h // 16), max(16, w // 16)
    mott = gaussian_filter(rng.standard_normal((mh, mw)).astype(np.float32), 6.0)
    mott = mott / (np.abs(mott).max() + 1e-9)
    mott_im = Image.fromarray(((mott * 0.5 + 0.5) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    mott_full = (np.asarray(mott_im, dtype=np.float32) / 255.0 - 0.5) * 2.0
    img += mott_full[..., None] * np.array([0.014, 0.011, 0.008], dtype=np.float32)
    # Subtle starlight/paper dust
    dust = np.zeros((h, w), dtype=np.float32)
    n = 550
    np.add.at(dust, (rng.integers(0, h, n), rng.integers(0, w, n)), (rng.pareto(2.5, n) * 0.05 + 0.02).astype(np.float32))
    sigma_d = max(0.8, 0.8 * (w / 1920.0))
    img += (gaussian_filter(dust, sigma_d) * 2.2)[..., None] * hx(p["core"]).astype(np.float32)
    r2 = ((xs - w / 2) / (0.72 * w)) ** 2 + ((ys - 0.48 * h) / (0.66 * h)) ** 2
    img *= (1.0 - 0.5 * smooth(r2 / 1.4))[..., None]
    return surf_from(np.clip(img, 0, 1), np.ones((h, w), dtype=np.float32))


@lru_cache(maxsize=8)
def sprite_glow(size: int = 512, falloff=(0.9, 14, 0.45, 60, 0.18, 170)) -> np.ndarray:
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    rr = np.hypot(xx - c, yy - c) * (512 / size)
    a1, r1, a2, r2, a3, r3 = falloff
    a = a1 * np.exp(-(rr / r1) ** 2) + a2 * np.exp(-(rr / r2) ** 2) + a3 * np.exp(-(rr / r3) ** 2)
    return np.clip(a, 0, 1)


@lru_cache(maxsize=16)
def glow_surface(hexcol: str) -> cairo.ImageSurface:
    return surf_from(hx(hexcol), sprite_glow())


@lru_cache(maxsize=8)
def streak_surface(hexcol: str) -> cairo.ImageSurface:
    w, h = 900, 24
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    a = 0.24 * np.exp(-((xx - w / 2) / 250) ** 2 - ((yy - h / 2) / 3.2) ** 2)
    return surf_from(hx(hexcol), a)


ERAS = [
    (1943, 1979.5, "eniac.jpg", 0.085, 3.5, "tubes"),
    (1979.5, 1993.5, "symbolics_lisp_chm.jpg", 0.12, 4.0, "lisp"),
    (1993.5, 2011.8, "sun_e3000_cluster.jpg", 0.11, 4.0, "rack"),
    (2011.8, 2019.5, "gpu_gtx1060_rear.jpg", 0.10, 9.0, "gpu"),
    (2019.5, 9999, "wmf_servers_2012.jpg", 0.10, 5.0, "lattice"),
]


@lru_cache(maxsize=16)
def _era_alpha(name: str, opacity: float, blur: float, fallback_kind: str, w: int, h: int) -> np.ndarray:
    p = IMG_DIR / name
    if p.exists():
        im = Image.open(p).convert("L")
        w0, h0 = im.size
        k = max(w / w0, h / h0)
        im = im.resize((int(w0 * k) + 1, int(h0 * k) + 1), Image.LANCZOS)
        x0, y0 = (im.size[0] - w) // 2, (im.size[1] - h) // 2
        L = gaussian_filter(np.asarray(im.crop((x0, y0, x0 + w, y0 + h)), float) / 255.0, blur * (w / 1920.0))
        L = np.clip((L - np.percentile(L, 5)) / (np.percentile(L, 99) - np.percentile(L, 5) + 1e-9), 0, 1)
    else:
        # Procedural low-contrast architectural hardware blueprint texture when photo is absent
        pw, ph = 960, 540 if w >= h else 960
        if w < h:
            pw, ph = 540, 960
        surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
        c = cairo.Context(surf)
        c.set_source_rgba(1, 1, 1, 0.65)
        if fallback_kind == "tubes":
            c.set_line_width(1.2)
            for x in range(40, pw, 64):
                c.move_to(x, 40); c.line_to(x, ph - 40); c.stroke()
                for y in range(70, ph - 50, 72):
                    c.arc(x, y, 10, 0, 6.283); c.stroke()
        elif fallback_kind == "lisp":
            c.set_line_width(1.2)
            for y in range(36, ph, 48):
                c.move_to(30, y); c.line_to(pw - 30, y); c.stroke()
            for x in range(60, pw, 96):
                c.rectangle(x, 50, 54, ph - 100); c.stroke()
        elif fallback_kind == "rack":
            c.set_line_width(1.0)
            for x in range(40, pw, 80):
                c.rectangle(x, 30, 64, ph - 60); c.stroke()
                for y in range(46, ph - 40, 18):
                    c.move_to(x + 8, y); c.line_to(x + 56, y); c.stroke()
        elif fallback_kind == "gpu":
            c.set_line_width(1.4)
            for i in range(18):
                y = 30 + i * (ph - 60) / 17
                c.move_to(20, y); c.line_to(pw * 0.45, y); c.line_to(pw * 0.55, y + (16 if i % 2 else -16)); c.line_to(pw - 20, y + (16 if i % 2 else -16)); c.stroke()
        else:
            c.set_line_width(1.0)
            step = 56
            for x in range(28, pw, step):
                for y in range(28, ph, step):
                    c.arc(x, y, 2.2, 0, 6.283); c.fill()
                    if x + step < pw:
                        c.move_to(x, y); c.line_to(x + step, y); c.stroke()
                    if y + step < ph:
                        c.move_to(x, y); c.line_to(x, y + step); c.stroke()
        raw = surf_alpha(surf)
        raw = gaussian_filter(raw, 2.2)
        im_r = Image.fromarray((np.clip(raw, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        L = np.asarray(im_r, float) / 255.0
        opacity *= 0.55

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xs - w / 2) / (0.62 * w)) ** 2 + ((ys - h / 2) / (0.55 * h)) ** 2
    return (opacity * (L**1.25) * (1.0 - smooth(r2 / 1.2))).astype(np.float32)


@lru_cache(maxsize=24)
def era_surface(name: str, opacity: float, blur: float, fallback_kind: str, palname: str, w: int, h: int) -> cairo.ImageSurface:
    return surf_from(hx(PAL[palname]["plate"]), _era_alpha(name, opacity, blur, fallback_kind, w, h))


@lru_cache(maxsize=64)
def photo_surface(name: str, max_w: int = 440, max_h: int = 520, mono: bool = False, cold: bool = False) -> cairo.ImageSurface:
    if "|" in name:
        ims = [Image.open(IMG_DIR / n).convert("RGB") for n in name.split("|")]
        hh = min(i.height for i in ims)
        ims = [i.resize((int(i.width * hh / i.height), hh), Image.LANCZOS) for i in ims]
        im = Image.new("RGB", (sum(i.width for i in ims) + 12 * (len(ims) - 1), hh), (20, 18, 15))
        x = 0
        for i in ims:
            im.paste(i, (x, 0))
            x += i.width + 12
    else:
        im = Image.open(IMG_DIR / name).convert("RGB")
    im.thumbnail((max_w, max_h), Image.LANCZOS)
    A = np.asarray(im, float) / 255.0
    g = A.mean(axis=2, keepdims=True)
    A = g * np.array([1.0, 0.95, 0.86]) if mono else mix(A, g, 0.45)
    A = 0.08 + 0.86 * A
    A = A * np.array([0.8, 0.88, 1.0]) * 0.8 if cold else A * np.array([1.0, 0.95, 0.86])
    h, w = A.shape[:2]
    pad = 40
    rgb = np.zeros((h + 2 * pad, w + 2 * pad, 3))
    sh = np.zeros((h + 2 * pad, w + 2 * pad))
    sh[pad + 14 : pad + 14 + h, pad + 8 : pad + 8 + w] = 1
    alpha = 0.55 * gaussian_filter(sh, 14)
    page = np.zeros_like(sh)
    page[pad : pad + h, pad : pad + w] = 1
    page = gaussian_filter(page, 0.7)
    rgb[pad : pad + h, pad : pad + w] = A
    alpha = page * 0.97 + (1 - page) * alpha
    return surf_from(rgb * (page > 0.01)[..., None], np.clip(alpha, 0, 1))


def has_claude_pose(pose: str | None) -> bool:
    return bool(pose) and (CLAUDE_DIR / f"claude_{pose}.jpg").exists()


@lru_cache(maxsize=16)
def claude_portrait_surface(pose: str, max_w_px: int, max_h_px: int) -> cairo.ImageSurface | None:
    """Load Miss Claude portrait at native 4K pixel resolution and feather her obsidian background
    into seamless transparency with soft radial + bottom fade so she blends naturally into the canvas."""
    path = CLAUDE_DIR / f"claude_{pose}.jpg"
    if not path.exists():
        return None
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_w_px, max_h_px), Image.LANCZOS)
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    h, w = rgb.shape[:2]

    # Subtle warm film grading so she harmonizes seamlessly with the obsidian-gold documentary look
    rgb = np.clip(rgb * np.array([1.01, 0.99, 0.95], dtype=np.float32), 0.0, 1.0)

    # Smooth elliptical + bottom fade mask so edges dissolve completely into the dark backdrop
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / (w * 0.48)
    ny = (yy - h * 0.45) / (h * 0.48)
    ell = 1.0 - smooth((np.sqrt(nx * nx + ny * ny) - 0.72) / 0.28)
    # Soft bottom feather (waist-up portrait dissolves gracefully at bottom)
    bot_fade = 1.0 - smooth((yy / h - 0.74) / 0.26)
    top_fade = smooth((yy / h) / 0.08)
    left_fade = smooth((xx / w) / 0.12)
    right_fade = 1.0 - smooth((xx / w - 0.88) / 0.12)

    # Luminance-assisted obsidian edge dissolve: very dark pixels near the periphery fade faster
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    bg_dist = smooth((lum - 0.045) / 0.09)
    edge_zone = 1.0 - ell * bot_fade
    alpha = ell * bot_fade * top_fade * left_fade * right_fade
    # Keep bright subject & rim glow crisp, dissolve dark background corners smoothly
    alpha = np.clip(alpha * (0.28 + 0.72 * np.maximum(bg_dist, 1.0 - edge_zone * 1.4)), 0.0, 1.0)
    alpha = gaussian_filter(alpha, max(1.0, 1.5 * (w / 450.0)))

    return surf_from(rgb, alpha, dither=False)


def text(ctx: cairo.Context, s: str, x: float, y: float, size: float, rgb, alpha: float = 1.0,
         font: str = SERIF, bold: bool = False, align: str = "left"):
    ctx.select_font_face(font, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    ext = ctx.text_extents(s)
    if align == "right":
        x -= ext.x_advance
    elif align == "center":
        x -= ext.x_advance / 2
    ctx.move_to(x, y)
    ctx.set_source_rgba(*rgb, alpha)
    ctx.show_text(s)
    return ext


@lru_cache(maxsize=384)
def glow_text(s: str, size: int, hexcol: str, bold: bool = False, scale: float = 2.0):
    """Text with a soft halo, rasterized natively at `size * scale` (4K-sharp!).
    Returns (surface, logical_w, logical_h, logical_baseline, scale)."""
    psize = max(8, int(round(size * scale)))
    pad = int(psize * 0.5)
    tmp = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    c = cairo.Context(tmp)
    c.select_font_face(SERIF, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(psize)
    e = c.text_extents(s)
    pw, ph = max(4, int(math.ceil(e.x_advance + 2 * pad))), max(4, int(math.ceil(psize * 1.4 + 2 * pad)))
    m = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
    c = cairo.Context(m)
    c.select_font_face(SERIF, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(psize)
    c.move_to(pad, pad + psize)
    c.set_source_rgba(1, 1, 1, 1)
    c.show_text(s)
    A = surf_alpha(m)
    a = np.clip(0.95 * A + 0.5 * gaussian_filter(A, psize * 0.07), 0, 1)
    surf = surf_from(hx(hexcol), a)
    return surf, pw / scale, ph / scale, (pad + psize) / scale, scale


def paint_glow_text(ctx: cairo.Context, gtuple, lx: float, ly: float, alpha: float) -> None:
    """Paint a native-resolution `glow_text` tuple at logical coordinates (lx, ly)."""
    surf, _, _, _, sc = gtuple
    ctx.save()
    ctx.translate(lx, ly)
    ctx.scale(1.0 / sc, 1.0 / sc)
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint_with_alpha(alpha)
    ctx.restore()


@lru_cache(None)
def diffusion_arrays(n: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Target portrait for Stable Diffusion denoising viz: Turing photo if present, else Miss Claude portrait."""
    p_turing = IMG_DIR / "turing_aged16.jpg"
    p_claude = CLAUDE_DIR / "claude_ponder.jpg"
    src = p_turing if p_turing.exists() else (p_claude if p_claude.exists() else None)
    if src is not None:
        im = Image.open(src).convert("L")
        w0, h0 = im.size
        side = min(w0, h0)
        im = im.crop(((w0 - side) // 2, int((h0 - side) * 0.18), (w0 - side) // 2 + side, int((h0 - side) * 0.18) + side))
        im = im.resize((n, n), Image.LANCZOS)
        img = np.asarray(im, float) / 255.0
        img = (img - img.min()) / (img.max() - img.min() + 1e-9)
    else:
        yy, xx = np.mgrid[0:n, 0:n] / float(n)
        img = np.clip(np.exp(-((xx - 0.5) ** 2 + (yy - 0.42) ** 2) / 0.06) + 0.6 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.85) ** 2) / 0.1), 0, 1)
    noise = np.clip(np.random.default_rng(2022).normal(0.5, 0.3, (n, n)), 0, 1)
    return img, noise
