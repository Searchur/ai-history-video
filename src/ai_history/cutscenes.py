"""Center-stage animated mini-cutscenes for landmark AI breakthroughs.

When a signature AI solves a major problem (ChatGPT awakening, DeepSeek-R1 shattering the compute
price wall, Gemini winning IMO Gold & decoding 1M DNA base pairs in AlphaGenome, OpenAI taming
Navier–Stokes turbulence, Claude verifying 17M Lean lines for the Riemann Hypothesis), the timeline
pauses gracefully and cuts to a 3–4s full-canvas animated vignette in the center of the screen.

Supports drop-in anime character PNGs in `assets/characters/` (matching the popular Bilibili
"大AI和小AI们" designs) with seamless luminance/alpha keying and multi-pose animation, AND includes
full native-4K procedural Cairo hero emblem/character choreography as an offline-ready default.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cairo
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .config import CHAR_DIR, GOLD_HEX, LATIN, MATH_FONT, SERIF, RenderSpec, hx, mix, smooth
from .fonts import draw_text_runs, measure_advance, set_font
from .graphics import glow_surface, glow_text, paint_glow_text, surf_from, text


@lru_cache(maxsize=24)
def load_character_sprite(filename: str, max_w_px: int, max_h_px: int) -> cairo.ImageSurface | None:
    """Load an optional character PNG from `assets/characters/` at native resolution.

    Supports both true RGBA transparent PNGs and solid pitch-black (#000000) studio renders,
    applying soft bottom feathering so the character blends seamlessly into the cutscene stage.
    """
    path = CHAR_DIR / filename
    if not path.exists():
        return None
    im = Image.open(path).convert("RGBA")
    im.thumbnail((max_w_px, max_h_px), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3].copy()
    h, w = rgb.shape[:2]

    # If the image is opaque (e.g. rendered on solid black), smoothly key out near-black background
    # and apply soft periphery feathering. If it is already a clean transparent RGBA cutout
    # (such as the CC BY-NC-SA 4.0 anime character sprites), keep its crisp native alpha intact!
    if float(alpha.min()) > 0.98:
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        alpha = smooth((lum - 0.03) / 0.08)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bot_fade = 1.0 - smooth((yy / h - 0.78) / 0.22)
        side_fade = smooth((xx / w) / 0.06) * (1.0 - smooth((xx / w - 0.94) / 0.06))
        top_fade = smooth((yy / h) / 0.04)
        alpha = np.clip(alpha * bot_fade * side_fade * top_fade, 0.0, 1.0)
        alpha = gaussian_filter(alpha, max(0.8, 1.1 * (w / 600.0)))
    return surf_from(rgb, alpha, dither=False)


def _draw_sprite_pair(
    ctx: cairo.Context,
    pose_a: str,
    pose_b: str,
    cx: float,
    cy: float,
    box_w: float,
    box_h: float,
    morph: float,
    alpha: float,
    sc: float,
    bob: float = 0.0,
    zoom: float = 1.0,
    accent_hex: str | None = None,
) -> bool:
    """Draw character pose A -> pose B crossfade if assets exist in `assets/characters/`.
    Adds a soft matching rim-backlight aura behind transparent anime cutouts so they integrate
    cinematically into the dark starry scene. Returns True if at least one sprite was drawn."""
    sa = load_character_sprite(pose_a, int(round(box_w * sc)), int(round(box_h * sc)))
    sb = load_character_sprite(pose_b, int(round(box_w * sc)), int(round(box_h * sc)))
    if sa is None and sb is None:
        return False
    if sa is None:
        sa = sb
    if sb is None:
        sb = sa

    if accent_hex:
        ctx.save()
        ctx.translate(cx, cy + bob)
        ctx.scale(1.15 * zoom, 1.35 * zoom)
        ctx.translate(-256, -256)
        ctx.set_source_surface(glow_surface(accent_hex), 0, 0)
        ctx.paint_with_alpha(0.32 * alpha)
        ctx.restore()

    for surf, weight in ((sa, 1.0 - morph), (sb, morph)):
        if surf is None or weight <= 0.01:
            continue
        pw = surf.get_width() / sc
        ph = surf.get_height() / sc
        ctx.save()
        ctx.translate(cx, cy + bob)
        ctx.scale(zoom, zoom)
        ctx.translate(-pw * 0.5, -ph * 0.5)
        ctx.scale(1.0 / sc, 1.0 / sc)
        ctx.set_source_surface(surf, 0, 0)
        ctx.get_source().set_filter(cairo.FILTER_GOOD)
        ctx.paint_with_alpha(alpha * weight)
        ctx.restore()
    return True


def _draw_dragon_wings_emblem(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, spread: float) -> None:
    """Stylized luminous White-Dragon wings + OpenAI hex-knot halo (ChatGPT 白龙娘 centerpiece)."""
    # Unfolding twin silver-white dragon wings (6 layered translucent feathers per side)
    for side in (-1.0, 1.0):
        for i in range(6):
            fi = i / 5.0
            ang = (-0.52 + 0.24 * i) * spread
            length = (310.0 - 34.0 * i) * (0.45 + 0.55 * spread)
            wid = 46.0 - 4.0 * i
            ctx.save()
            ctx.translate(cx + side * 48.0, cy - 15.0 + i * 14.0)
            ctx.scale(side, 1.0)
            ctx.rotate(ang + 0.04 * math.sin(u * 10.0 + i))
            # Outer soft silver-lavender glow feather
            ctx.move_to(0, 0)
            ctx.curve_to(length * 0.35, -wid, length * 0.78, -wid * 0.65, length, -wid * 0.12)
            ctx.curve_to(length * 0.72, wid * 0.35, length * 0.32, wid * 0.42, 0, 10.0)
            ctx.close_path()
            col = mix(hx("#e8eefc"), hx("#c8b8f5"), fi * 0.55)
            ctx.set_source_rgba(*col, (0.20 + 0.14 * (1.0 - fi)) * a)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.95, 0.97, 1.0, (0.55 - 0.06 * i) * a)
            ctx.set_line_width(1.6)
            ctx.stroke()
            ctx.restore()

    # Crystalline white dragon horns crown above the halo
    for side in (-1.0, 1.0):
        ctx.save()
        ctx.translate(cx, cy - 95.0)
        ctx.scale(side, 1.0)
        ctx.move_to(26, 22)
        ctx.curve_to(54, -8, 68, -42, 46, -78)
        ctx.curve_to(48, -38, 34, -12, 12, 14)
        ctx.close_path()
        ctx.set_source_rgba(0.92, 0.95, 1.0, 0.78 * a)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.75, 0.82, 1.0, 0.9 * a)
        ctx.set_line_width(1.5)
        ctx.stroke()
        ctx.restore()

    # Rotating silver-gold OpenAI hexagonal bloom knot in center
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(u * 1.4)
    for k in range(6):
        th = k * math.pi / 3.0
        ctx.save()
        ctx.rotate(th)
        ctx.set_source_rgba(0.96, 0.98, 1.0, 0.85 * a)
        ctx.set_line_width(3.0)
        ctx.arc(0, -34, 34, -math.pi * 0.65, math.pi * 0.48)
        ctx.stroke()
        ctx.restore()
    ctx.restore()


def _draw_whale_emblem(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, dash: float) -> None:
    """Luminous leaping DeepSeek blue starry whale + ocean wave ribbon (DeepSeek 鲸鱼娘 centerpiece)."""
    # Sweeping sapphire wave ribbons behind
    for k in range(5):
        ctx.set_source_rgba(0.24, 0.68, 1.0, (0.28 + 0.12 * (k % 2)) * a)
        ctx.set_line_width(3.0 - 0.35 * k)
        for j in range(60):
            f = j / 59.0
            wx = cx - 440 + f * 720 * (0.5 + 0.5 * dash)
            wy = cy + 60 + k * 24 + 26 * math.sin(f * 7.0 - u * 11.0 + k * 0.8)
            ctx.line_to(wx, wy) if j else ctx.move_to(wx, wy)
        ctx.stroke()

    # Stylized leaping celestial whale silhouette (facing right, surging toward wall)
    ctx.save()
    ctx.translate(cx + (dash - 0.5) * 140.0, cy - 20.0 * math.sin(u * math.pi))
    ctx.rotate(-0.14 * math.cos(u * math.pi))
    ctx.scale(1.15, 1.15)
    # Whale body
    ctx.move_to(-150, 10)
    ctx.curve_to(-90, -78, 35, -86, 118, -28)
    ctx.curve_to(146, -8, 148, 22, 112, 34)
    ctx.curve_to(52, 54, -38, 42, -96, 18)
    # Graceful whale tail fluke
    ctx.curve_to(-136, 48, -172, 66, -198, 48)
    ctx.curve_to(-172, 26, -158, 12, -148, 2)
    ctx.curve_to(-174, -14, -192, -32, -178, -50)
    ctx.curve_to(-152, -32, -138, -8, -150, 10)
    ctx.close_path()
    grad = cairo.LinearGradient(-180, -60, 140, 40)
    grad.add_color_stop_rgba(0.0, 0.14, 0.42, 0.96, 0.82 * a)
    grad.add_color_stop_rgba(0.55, 0.30, 0.72, 1.0, 0.90 * a)
    grad.add_color_stop_rgba(1.0, 0.85, 0.96, 1.0, 0.95 * a)
    ctx.set_source(grad)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.82, 0.95, 1.0, 0.95 * a)
    ctx.set_line_width(2.4)
    ctx.stroke()
    # Cute bright eye & starry constellations inside the whale
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.95 * a)
    ctx.arc(82, -8, 4.5, 0, 2 * math.pi); ctx.fill()
    for sx_, sy_, sr_ in ((-40, -18, 2.6), (5, -28, 3.2), (38, -4, 2.2), (-15, 10, 2.4), (-82, 0, 2.0)):
        ctx.arc(sx_, sy_, sr_, 0, 2 * math.pi); ctx.fill()
    ctx.restore()


def _draw_gemini_star_emblem(ctx: cairo.Context, cx: float, cy: float, u: float, a: float) -> None:
    """Heterochromia twin-color (sapphire blue + amethyst violet) four-pointed Gemini star + cat-ear crown."""
    # Dual interlocking orbits (blue + violet)
    for idx, (col, tilt, spd) in enumerate(((hx("#4ea8ff"), 0.32, 1.8), (hx("#b37aff"), -0.32, -1.5))):
        ctx.save()
        ctx.translate(cx, cy)
        ctx.rotate(tilt + 0.12 * math.sin(u * 4.0 + idx))
        ctx.set_source_rgba(*col, 0.65 * a)
        ctx.set_line_width(2.4)
        for j in range(65):
            th = 2 * math.pi * j / 64.0
            px, py = 185 * math.cos(th), 68 * math.sin(th)
            ctx.line_to(px, py) if j else ctx.move_to(px, py)
        ctx.stroke()
        pth = u * spd * 4.0 + idx * 2.2
        ctx.set_source_rgba(1.0, 0.97, 0.92, a)
        ctx.arc(185 * math.cos(pth), 68 * math.sin(pth), 6.0, 0, 2 * math.pi); ctx.fill()
        ctx.restore()

    # Sleek glowing cat-ear silhouette crest above star (nod to Gemini 异色瞳猫娘!)
    for side, col in ((-1.0, hx("#4ea8ff")), (1.0, hx("#c084fc"))):
        ctx.save()
        ctx.translate(cx, cy - 92)
        ctx.scale(side, 1.0)
        ctx.move_to(26, 20); ctx.line_to(68, -44); ctx.line_to(84, 24); ctx.close_path()
        ctx.set_source_rgba(*col, 0.34 * a); ctx.fill_preserve()
        ctx.set_source_rgba(*col, 0.85 * a); ctx.set_line_width(2.2); ctx.stroke()
        ctx.restore()

    # Iconic Gemini 4-pointed diamond star with heterochromia gradient (blue -> violet -> gold)
    r_out = 96.0 + 10.0 * math.sin(u * 8.0)
    r_in = 22.0
    ctx.save()
    ctx.translate(cx, cy)
    ctx.rotate(0.08 * math.sin(u * 5.0))
    ctx.move_to(0, -r_out)
    ctx.curve_to(r_in * 0.4, -r_in, r_in, -r_in * 0.4, r_out, 0)
    ctx.curve_to(r_in, r_in * 0.4, r_in * 0.4, r_in, 0, r_out)
    ctx.curve_to(-r_in * 0.4, r_in, -r_in, r_in * 0.4, -r_out, 0)
    ctx.curve_to(-r_in, -r_in * 0.4, -r_in * 0.4, -r_in, 0, -r_out)
    ctx.close_path()
    grad = cairo.LinearGradient(-r_out, -r_out, r_out, r_out)
    grad.add_color_stop_rgba(0.0, 0.32, 0.72, 1.0, 0.92 * a)
    grad.add_color_stop_rgba(0.5, 0.95, 0.96, 1.0, 0.98 * a)
    grad.add_color_stop_rgba(1.0, 0.78, 0.52, 1.0, 0.92 * a)
    ctx.set_source(grad)
    ctx.fill_preserve()
    ctx.set_source_rgba(1.0, 0.98, 0.95, 0.95 * a)
    ctx.set_line_width(2.0)
    ctx.stroke()
    ctx.restore()


def _draw_claude_sunburst_emblem(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, open_k: float) -> None:
    """Warm Terracotta-Orange (#D97757) & Ivory-White Claude sunburst halo + opening antique grimoire."""
    terra = hx("#d97757")
    ivory = hx("#fff4e4")

    # Rotating 12-ray Claude terracotta sunburst halo
    ctx.save()
    ctx.translate(cx, cy - 34)
    ctx.rotate(u * 0.45)
    for i in range(12):
        th = i * 2 * math.pi / 12.0
        r0 = 28.0
        r1 = (112.0 if i % 2 == 0 else 82.0) * (0.65 + 0.35 * open_k)
        ctx.set_source_rgba(*mix(terra, ivory, 0.35 if i % 2 == 0 else 0.1), (0.88 if i % 2 == 0 else 0.62) * a)
        ctx.set_line_width(7.5 if i % 2 == 0 else 4.5)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(r0 * math.cos(th), r0 * math.sin(th))
        ctx.line_to(r1 * math.cos(th), r1 * math.sin(th))
        ctx.stroke()
    ctx.restore()

    # Opening Ivory & Terracotta Aristocrat Grimoire below the sunburst
    ctx.save()
    ctx.translate(cx, cy + 92)
    spread = 0.25 + 0.75 * open_k
    pw = 132.0 * spread
    ph = 74.0
    for side in (-1.0, 1.0):
        ctx.save()
        ctx.scale(side, 1.0)
        # Book page leaf
        ctx.move_to(0, 12)
        ctx.curve_to(pw * 0.42, -16, pw * 0.80, -8, pw, 4)
        ctx.line_to(pw * 0.92, ph)
        ctx.curve_to(pw * 0.60, ph - 12, pw * 0.28, ph - 6, 0, ph + 6)
        ctx.close_path()
        ctx.set_source_rgba(*ivory, 0.20 * a)
        ctx.fill_preserve()
        ctx.set_source_rgba(*mix(terra, ivory, 0.45), 0.90 * a)
        ctx.set_line_width(2.4)
        ctx.stroke()
        # Subtle script lines on pages
        ctx.set_source_rgba(*ivory, 0.45 * a)
        ctx.set_line_width(1.2)
        for ln in range(4):
            ly = 16 + ln * 12
            ctx.move_to(14, ly); ctx.line_to(pw * 0.78, ly - 3); ctx.stroke()
        ctx.restore()
    ctx.restore()


def draw_cutscene(
    ctx: cairo.Context,
    t: float,
    cs: dict,
    spec: RenderSpec,
) -> float:
    """Render a center-stage animated mini-cutscene if `t` falls inside `cs`.

    Returns effective cutscene opacity (0..1) so caller can optionally add impact shake.
    """
    t0, t1 = cs["t0"], cs["t1"]
    if not (t0 <= t <= t1):
        return 0.0
    dur = max(0.1, t1 - t0)
    u = (t - t0) / dur  # 0..1 progress through cutscene
    fade_in = float(smooth(u / 0.14))
    fade_out = 1.0 - float(smooth((u - 0.86) / 0.14))
    a = fade_in * fade_out
    if a <= 0.005:
        return 0.0

    W, H = spec.logical_w, spec.logical_h
    sc = spec.scale
    cx, cy = W * 0.50, H * 0.49
    kind = cs["kind"]
    accent = hx(cs["accent"])

    # 1. Cinematic dark backdrop veil + radial spotlight
    ctx.set_source_rgba(0.025, 0.022, 0.020, 0.88 * a)
    ctx.paint()

    ctx.save()
    ctx.translate(cx, cy)
    aura_sc = 1.75 + 0.30 * math.sin(u * math.pi)
    ctx.scale(aura_sc * 1.4, aura_sc)
    ctx.translate(-256, -256)
    ctx.set_source_surface(glow_surface(cs["accent"]), 0, 0)
    ctx.paint_with_alpha(0.36 * a)
    ctx.restore()

    # 2. Domain-specific animated VFX & center-stage character performance
    if kind == "chatgpt_awaken":
        # White Dragon ChatGPT awakening: silver-gold prompt starfall + unfolding wings + 1M users counter
        spread = float(smooth((u - 0.06) / 0.42))
        surge = float(smooth((u - 0.45) / 0.25))
        # Orbiting prompt light ribbons & particles
        rng = np.random.default_rng(20221130)
        n_p = 90
        angs = rng.uniform(0, 2 * math.pi, n_p)
        rads = rng.uniform(140, 760, n_p)
        spds = rng.uniform(0.3, 1.2, n_p)
        for ang, rad, spd in zip(angs, rads, spds):
            r_now = rad * (0.45 + 0.75 * spread)
            th = ang + u * spd * 1.6
            px, py = cx + r_now * math.cos(th), cy + r_now * 0.56 * math.sin(th)
            ctx.set_source_rgba(0.94, 0.96, 1.0, (0.25 + 0.65 * surge) * a)
            ctx.arc(px, py, 2.0 + 2.5 * (rad / 760.0), 0, 2 * math.pi); ctx.fill()
        # Expanding awakening shockwave rings
        for k in range(3):
            rk = ((u * 1.5 - 0.18 * k) % 1.0)
            if u > 0.18 * k:
                ctx.set_source_rgba(*mix(accent, np.array([1.0, 1.0, 1.0]), 0.4), (1.0 - rk) * 0.55 * a)
                ctx.set_line_width(2.5)
                ctx.arc(cx, cy, 70 + 620 * rk, 0, 2 * math.pi); ctx.stroke()
        # Subtle ambient dragon-wing aura behind the anime character + full-body White Dragon sprite
        _draw_dragon_wings_emblem(ctx, cx, cy - 18, u, a * 0.24, spread)
        drew_char = _draw_sprite_pair(
            ctx, "chatgpt_awaken.png", "chatgpt_awaken.png",
            cx, H * 0.475, 480, 520, 0.0, a, sc,
            bob=18 * (1.0 - spread) - 7 * math.sin(u * math.pi),
            zoom=0.92 + 0.10 * spread,
            accent_hex=cs["accent"],
        )
        if not drew_char:
            _draw_dragon_wings_emblem(ctx, cx, cy - 10, u, a, spread)
        # Live animated user count readout: 0 -> 1,000,000
        cnt_k = float(smooth((u - 0.22) / 0.45))
        users = int(round(1_000_000 * (cnt_k ** 1.8)))
        gt_u = glow_text(f"{users:,} 用户", 74, "#fff4d8", True, sc)
        paint_glow_text(ctx, gt_u, (W - gt_u[1]) * 0.5, H * 0.81 - gt_u[3], a * float(smooth((u - 0.18) / 0.15)))
        text(ctx, "上线仅 5 天破百万 · 两个月破亿 · 大模型时代正式引爆", W * 0.5, H * 0.87, 29, hx("#e8edf8"), 0.90 * a, align="center")

    elif kind == "deepseek_r1":
        # DeepSeek Whale-girl shattering the "$60 / 1M tokens" compute barrier into "$2.19 Open-Source Wave"
        hit_u = 0.46
        pre = float(smooth(u / hit_u))
        post = float(smooth((u - hit_u) / 0.36))
        wall_x = W * 0.67
        # Sweeping ocean wave aura behind the anime character
        _draw_whale_emblem(ctx, W * 0.38, cy + 20, u, a * 0.22, pre)
        # Character: profile surging right toward the $60 wall -> turning front smiling on shatter!
        drew_char = _draw_sprite_pair(
            ctx, "deepseek_dive.png", "deepseek_strike.png",
            mix(W * 0.28, W * 0.40, pre), H * 0.485, 460, 530,
            float(smooth((u - 0.42) / 0.18)), a, sc,
            bob=7 * math.sin(u * 6.0), zoom=0.94 + 0.08 * post,
            accent_hex=cs["accent"],
        )
        if not drew_char:
            _draw_whale_emblem(ctx, W * 0.40, cy, u, a, pre)

        if u < hit_u:
            # High-cost closed wall standing tall
            ctx.set_source_rgba(0.95, 0.38, 0.28, 0.22 * a)
            ctx.rectangle(wall_x - 24, H * 0.22, 48, H * 0.50); ctx.fill()
            ctx.set_source_rgba(1.0, 0.55, 0.42, 0.92 * a); ctx.set_line_width(3.0)
            ctx.rectangle(wall_x - 24, H * 0.22, 48, H * 0.50); ctx.stroke()
            text(ctx, "$60", wall_x + 48, H * 0.44, 62, hx("#ff8a75"), a, bold=True)
            text(ctx, "闭源高价算力墙", wall_x + 48, H * 0.51, 28, hx("#f0c6bc"), 0.88 * a)
        else:
            # Shattering wall shards flying outward + cyan-blue shockwave!
            rng = np.random.default_rng(20250120)
            for _ in range(44):
                sx0 = wall_x + rng.uniform(-22, 22)
                sy0 = rng.uniform(H * 0.22, H * 0.72)
                vx = rng.uniform(180, 780)
                vy = rng.uniform(-320, 320)
                sz = rng.uniform(10, 34)
                px = sx0 + vx * post
                py = sy0 + vy * post + 240 * post * post
                sh_a = max(0.0, 1.0 - post * 1.15) * a
                ctx.save(); ctx.translate(px, py); ctx.rotate(post * rng.uniform(-5, 5))
                ctx.set_source_rgba(0.42, 0.84, 1.0, 0.85 * sh_a)
                ctx.rectangle(-sz * 0.5, -sz * 0.25, sz, sz * 0.5); ctx.fill()
                ctx.restore()
            # Bright cyan shockwave ring at impact point
            ctx.set_source_rgba(0.48, 0.88, 1.0, max(0.0, 1.0 - post) * 0.9 * a)
            ctx.set_line_width(5.0)
            ctx.arc(wall_x, cy, 30 + 680 * post, 0, 2 * math.pi); ctx.stroke()
            # Impact flash
            if u < hit_u + 0.08:
                fl_k = 1.0 - (u - hit_u) / 0.08
                ctx.set_source_rgba(0.75, 0.94, 1.0, 0.35 * fl_k * a); ctx.paint()
            # Blazing $2.19 open-source victory readout
            gt_p = glow_text("$2.19 · 开源破壁", 74, "#6ad2ff", True, sc)
            paint_glow_text(ctx, gt_p, W * 0.55 - gt_p[1] * 0.15, H * 0.48 - gt_p[3], a * float(smooth(post / 0.35)))
            text(ctx, "国产开源推理模型登顶全球榜单 · 推理成本骤降 96%", W * 0.5, H * 0.82, 30, hx("#d4efff"), 0.92 * a, align="center")

    elif kind == "gemini_imo":
        # Gemini Heterochromia Cat-girl: 6 IMO constellation rings lighting 5 golden stars -> 35/42 Gold!
        morph = float(smooth((u - 0.36) / 0.14))
        _draw_gemini_star_emblem(ctx, cx, cy - 16, u, a * 0.24)
        drew_char = _draw_sprite_pair(
            ctx, "gemini_think.png", "gemini_star.png",
            cx, H * 0.475, 460, 520, morph, a, sc,
            bob=-7 * math.sin(u * 5.0), zoom=0.94 + 0.08 * morph,
            accent_hex=cs["accent"],
        )
        if not drew_char:
            _draw_gemini_star_emblem(ctx, cx, cy - 10, u, a)
        # 6 IMO problem constellations arching cleanly around left & right of Gemini!
        for k in range(6):
            ang = math.pi * (1.10 - 0.24 * k)
            px = cx + 490 * math.cos(ang)
            py = cy + 68 - 255 * math.sin(ang)
            solved = k < 5
            lit = float(smooth((u - (0.14 + 0.095 * k)) / 0.12)) if solved else 0.0
            col = mix(hx("#6378a8"), hx(GOLD_HEX), lit)
            ctx.set_source_rgba(*col, (0.35 + 0.65 * lit) * a)
            ctx.set_line_width(2.6)
            ctx.new_sub_path()
            ctx.arc(px, py, 34, 0, 2 * math.pi); ctx.stroke()
            if lit > 0.05:
                ctx.save(); ctx.translate(px, py); ctx.scale(0.32 * lit, 0.32 * lit); ctx.translate(-256, -256)
                ctx.set_source_surface(glow_surface(GOLD_HEX), 0, 0); ctx.paint_with_alpha(0.75 * lit * a); ctx.restore()
            text(ctx, f"P{k + 1}", px, py + 9, 26, col, (0.55 + 0.45 * lit) * a, bold=True, align="center")
            if lit > 0.3:
                text(ctx, "7/7", px, py + 58, 22, hx(GOLD_HEX), lit * a, bold=True, align="center")
        gold_k = float(smooth((u - 0.58) / 0.18))
        gt_g = glow_text("35 / 42 · IMO 官方认证金牌", 64, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt_g, (W - gt_g[1]) * 0.5, H * 0.82 - gt_g[3], gold_k * a)
        text(ctx, "4.5 小时自然语言直出证明 · 首次达到国际数学奥赛官方金牌标准", W * 0.5, H * 0.88, 27, hx("#d8d4ff"), 0.88 * gold_k * a, align="center")

    elif kind == "gemini_genome":
        # Gemini AlphaGenome (Biology/Science!): full-widescreen 3D rotating DNA helix + 1M base-pair scan
        n_bp = 56
        scan_x = W * (0.06 + 0.88 * float(smooth(u / 0.82)))
        for i in range(n_bp):
            f = i / (n_bp - 1)
            x = W * (0.06 + 0.88 * f)
            ph = f * 5.2 * math.pi - u * 6.5
            amp = 135.0
            y1 = cy + amp * math.sin(ph)
            y2 = cy - amp * math.sin(ph)
            z = math.cos(ph)
            near = max(0.0, 1.0 - abs(x - scan_x) / 140.0)
            col_bp = mix(hx("#4ea8ff") if i % 2 == 0 else hx("#b37aff"), hx("#6ef2ff"), near)
            ctx.set_source_rgba(*col_bp, (0.20 + 0.36 * abs(z) + 0.32 * near) * a)
            ctx.set_line_width(2.0 + 2.2 * near)
            ctx.move_to(x, y1); ctx.line_to(x, y2); ctx.stroke()
            for yy, zv in ((y1, z), (y2, -z)):
                ctx.set_source_rgba(*col_bp, (0.42 + 0.48 * max(0.0, zv)) * a)
                ctx.arc(x, yy, 4.5 + 3.0 * max(0.0, zv) + 2.5 * near, 0, 2 * math.pi); ctx.fill()
        # Laser genome scan beam
        ctx.set_source_rgba(0.45, 0.94, 1.0, 0.55 * a); ctx.set_line_width(2.4)
        ctx.move_to(scan_x, H * 0.18); ctx.line_to(scan_x, H * 0.76); ctx.stroke()
        # Center Gemini anime character in front of DNA helix
        morph = float(smooth((u - 0.36) / 0.14))
        drew_char = _draw_sprite_pair(
            ctx, "gemini_think.png", "gemini_star.png",
            cx, H * 0.475, 450, 515, morph, a, sc,
            bob=6 * math.sin(u * 5.0), zoom=0.94 + 0.07 * morph,
            accent_hex=cs["accent"],
        )
        if not drew_char:
            _draw_gemini_star_emblem(ctx, cx, cy - 10, u, a * 0.92)
        gt_d = glow_text("1,000,000 DNA 碱基", 68, "#7ce8ff", True, sc)
        paint_glow_text(ctx, gt_d, (W - gt_d[1]) * 0.5, H * 0.81 - gt_d[3], a * float(smooth((u - 0.16) / 0.16)))
        text(ctx, "AlphaGenome 登上《Nature》· AI 进入生命密码高精度预测时代", W * 0.5, H * 0.87, 28, hx("#d6eeff"), 0.90 * a, align="center")

    elif kind == "chatgpt_ns":
        # OpenAI White Dragon taming chaotic Navier-Stokes fluid vortices into ordered laminar streamlines!
        tame = float(smooth((u - 0.42) / 0.34))
        vortices = [(W * 0.25, H * 0.42, 1.0), (W * 0.74, H * 0.46, -1.0), (W * 0.50, H * 0.60, 0.8)]
        for row in range(16):
            y_base = H * (0.18 + 0.58 * row / 15.0)
            col_s = mix(hx("#6da4e8"), hx("#f6d99c"), tame)
            ctx.set_source_rgba(*col_s, (0.26 + 0.30 * tame) * a)
            ctx.set_line_width(1.6 + 1.0 * tame)
            for j in range(64):
                x = W * (0.04 + 0.92 * j / 63.0)
                dy = 0.0
                for vx, vy, sgn in vortices:
                    dx_, dy_ = x - vx, y_base - vy
                    r2 = dx_ * dx_ + dy_ * dy_ + 9000.0
                    dy += sgn * 82000.0 * math.sin(math.atan2(dy_, dx_) * 2.0 + u * 8.0) / r2
                y = y_base + (1.0 - tame) * dy * 1.8 + tame * 14.0 * math.sin(x * 0.008 - u * 7.0)
                ctx.line_to(x, y) if j else ctx.move_to(x, y)
            ctx.stroke()

        # White Dragon facing turbulent flow -> turning full front wings spread as laminar order returns!
        pose_turn = float(smooth((u - 0.40) / 0.14))
        _draw_dragon_wings_emblem(ctx, cx, cy - 22, u, a * 0.20, 0.45 + 0.55 * tame)
        drew_char = _draw_sprite_pair(
            ctx, "chatgpt_vortex.png", "chatgpt_awaken.png",
            cx, H * 0.470, 480, 520, pose_turn, a, sc,
            bob=-7 * math.sin(u * 4.5), zoom=0.94 + 0.08 * tame,
            accent_hex=cs["accent"],
        )
        if not drew_char:
            _draw_dragon_wings_emblem(ctx, cx, cy - 16, u, a, 0.45 + 0.55 * tame)

        # Glowing Navier-Stokes PDE emerging cleanly below character
        eq_a = float(smooth((u - 0.34) / 0.22)) * a
        set_font(ctx, MATH_FONT, bold=False, size=48)
        eq = "∂u/∂t + (u·∇)u = −∇p + νΔu + f"
        ew = measure_advance(ctx, eq, MATH_FONT, 48, bold=False)
        ctx.set_source_rgba(*hx("#fff2d0"), eq_a)
        ctx.move_to((W - ew) * 0.5, H * 0.80)
        draw_text_runs(ctx, eq, MATH_FONT, 48, bold=False)
        text(ctx, "千禧年难题破冰（带光滑外力项 · 克雷研究所评审中）", W * 0.5, H * 0.865, 28, hx("#efe3c6"), 0.90 * eq_a, align="center")

    elif kind == "claude_riemann":
        # Terracotta-Orange Miss Claude lighting up the Riemann critical line Re(s)=1/2 + 17M Lean code rain!
        open_k = float(smooth((u - 0.08) / 0.34))
        morph = float(smooth((u - 0.34) / 0.14))

        # Left stage: Complex plane critical strip + Re(s) = 1/2 + non-trivial zeros igniting!
        lx0, lxw = W * 0.06, W * 0.25
        lmid = lx0 + lxw * 0.5
        ctx.set_source_rgba(0.85, 0.47, 0.34, 0.14 * a)
        ctx.rectangle(lx0 + lxw * 0.2, H * 0.20, lxw * 0.6, H * 0.52); ctx.fill()
        ctx.set_source_rgba(*hx("#f4b678"), 0.85 * a); ctx.set_line_width(2.4)
        ctx.move_to(lmid, H * 0.20); ctx.line_to(lmid, H * 0.72); ctx.stroke()
        text(ctx, "Re(s) = ½", lmid, H * 0.18, 24, hx("#ffd59e"), 0.92 * a, font=MATH_FONT, align="center")
        zeros = (14.13, 21.02, 25.01, 30.42, 32.94, 37.59, 40.92, 43.33, 48.01)
        for zi, zv in enumerate(zeros):
            zk = float(smooth((u - (0.14 + 0.065 * zi)) / 0.10))
            if zk <= 0.01:
                continue
            zy = H * (0.68 - 0.44 * zi / (len(zeros) - 1))
            ctx.set_source_rgba(*hx("#ffd978"), zk * a)
            ctx.arc(lmid, zy, 5.5, 0, 2 * math.pi); ctx.fill()
            ctx.set_source_rgba(*hx("#d97757"), (1.0 - 0.5 * zk) * zk * a)
            ctx.set_line_width(1.8)
            ctx.arc(lmid, zy, 8.0 + 18.0 * zk, 0, 2 * math.pi); ctx.stroke()
            text(ctx, f"½ + {zv:.2f}i", lmid + 18, zy + 7, 19, hx("#ffe8c8"), 0.82 * zk * a, font=LATIN)

        # Right stage: Cascading Lean 4 formal proof verification stream (17,000,000 lines!)
        rx0 = W * 0.69
        lean_lines = (
            "theorem riemann_hypothesis :",
            "  ∀ s : ℂ, riemannZeta s = 0 →",
            "  0 < s.re ∧ s.re < 1 → s.re = 1/2",
            "lemma explicit_zero_free_strip ...",
            "lemma selberg_mollifier_bound ...",
            "lemma spectral_trace_positivity ...",
            "lemma hardy_Z_sign_changes ...",
            "#check LeanFRO.verify_kernel  -- OK",
            "✓ Mathlib 4 kernel check passed",
            "✓ 0 sorry · 0 custom axioms",
        )
        scroll = u * 210.0
        line_h = 36.0
        span_h = len(lean_lines) * line_h
        for li in range(len(lean_lines)):
            txt = lean_lines[li]
            ly = H * 0.22 + ((li * line_h - scroll) % span_h)
            edge = float(smooth((ly - H * 0.21) / 42.0)) * (1.0 - float(smooth((ly - (H * 0.22 + span_h - 50.0)) / 48.0)))
            is_ok = txt.startswith("✓") or "#check" in txt
            col_l = hx("#7ce8a4") if is_ok else hx("#f2cfb0")
            text(ctx, txt, rx0, ly, 19, col_l, (0.88 if is_ok else 0.58) * edge * a, font=LATIN)
        lines_done = int(round(17_000_000 * float(smooth((u - 0.18) / 0.52))))
        text(ctx, f"{lines_done:,} 行 Lean 4", rx0, H * 0.74, 28, hx("#7ce8a4"), 0.95 * a, bold=True)
        text(ctx, "Lean FRO & Mathlib 核验通过", rx0, H * 0.78, 21, hx("#e8d5c2"), 0.85 * a)

        # Center stage: Terracotta-Orange Miss Claude (side profile -> full regal front reveal!)
        _draw_claude_sunburst_emblem(ctx, cx, cy - 18, u, a * 0.22, open_k)
        drew_char = _draw_sprite_pair(
            ctx, "claude_open.png", "claude_riemann.png",
            cx, H * 0.475, 460, 520, morph, a, sc,
            bob=-6 * math.sin(u * 4.0), zoom=0.94 + 0.08 * morph,
            accent_hex=cs["accent"],
        )
        if not drew_char:
            _draw_claude_sunburst_emblem(ctx, cx, cy - 8, u, a, open_k)

        gt_r = glow_text("ζ(½ + it) = 0", 60, "#ffd99a", True, sc)
        paint_glow_text(ctx, gt_r, (W - gt_r[1]) * 0.5, H * 0.815 - gt_r[3], a * float(smooth((u - 0.30) / 0.20)))
        text(ctx, "Alpöge × Claude · 困扰数学界 167 年的千禧难题迎来形式化证明（学界审读中）", W * 0.5, H * 0.875, 26, hx("#f7e5d2"), 0.90 * a, align="center")

    # 3. Sleek cinema letterbox bars & top header badge
    bar_h = 66.0 * float(smooth(u / 0.16)) * (1.0 - float(smooth((u - 0.84) / 0.16)))
    ctx.set_source_rgba(0.015, 0.014, 0.013, 0.96 * a)
    ctx.rectangle(0, 0, W, bar_h); ctx.fill()
    ctx.rectangle(0, H - bar_h, W, bar_h); ctx.fill()
    ctx.set_source_rgba(*accent, 0.45 * a); ctx.set_line_width(1.2)
    ctx.move_to(0, bar_h); ctx.line_to(W, bar_h); ctx.stroke()
    ctx.move_to(0, H - bar_h); ctx.line_to(W, H - bar_h); ctx.stroke()

    # Top title strip inside cutscene frame
    badge = cs["badge"]
    bw = measure_advance(ctx, badge, SERIF, 22, bold=True) + 24
    bx = (W - bw) * 0.5
    by = bar_h + 22.0
    ctx.set_source_rgba(0.05, 0.04, 0.04, 0.80 * a); ctx.rectangle(bx, by, bw, 32); ctx.fill()
    ctx.set_source_rgba(*accent, 0.90 * a); ctx.set_line_width(1.4); ctx.rectangle(bx, by, bw, 32); ctx.stroke()
    text(ctx, badge, W * 0.5, by + 23, 22, accent, a, bold=True, align="center")
    gt_t = glow_text(cs["title"], 46, "#fff4e2", True, sc)
    paint_glow_text(ctx, gt_t, (W - gt_t[1]) * 0.5, by + 84 - gt_t[3], a)

    return a
