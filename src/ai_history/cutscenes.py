"""Center-stage animated mini-cutscenes for landmark AI breakthroughs.

When a signature AI solves a major problem, the timeline pauses gracefully and cuts to a
full-canvas animated vignette starring the CC BY-NC-SA 4.0 anime character sprites
(`assets/characters/`, original designs by ZipZipPipe / sheets by lmy414/ai-chan-sheets).

Each cutscene features:
1. Task-specific kinetic character choreography (hydro-dash wall smash, live IMO ray-solving,
   DNA helix scanning flight, Navier–Stokes turbulence-taming shockwave, floating grimoire
   igniting Riemann zeros, elliptic-curve rational-point chord weaving for BSD).
2. Quiet, subordinate peripheral notes ("同日/同期附带成果") subtly listing same-day or
   same-batch companion conjectures and milestones without stealing focus from the centerpiece.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cairo
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .config import CHAR_DIR, GOLD_HEX, LATIN, MATH_FONT, SERIF, RenderSpec, hx, mix, smooth
from .fonts import draw_text_runs, measure_advance, set_font
from .graphics import glow_surface, glow_text, paint_glow_text, surf_from, text


@lru_cache(maxsize=32)
def load_character_sprite(filename: str, max_w_px: int, max_h_px: int) -> cairo.ImageSurface | None:
    """Load an optional character PNG from `assets/characters/` at native resolution.

    Preserves crisp native alpha for pre-extracted transparent RGBA cutouts; falls back to
    luminance keying + edge feathering only for opaque black-background studio renders.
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


def _draw_animated_sprite(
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
    *,
    angle: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    flip_a: bool = False,
    accent_hex: str | None = None,
    afterimages: tuple[tuple[float, float, float, float], ...] = (),
) -> bool:
    """Draw a kinetically animated anime character sprite with tilt, squash-and-stretch,
    optional motion-blur afterimage trails, and matching rim-backlight aura."""
    sa = load_character_sprite(pose_a, int(round(box_w * sc)), int(round(box_h * sc)))
    sb = load_character_sprite(pose_b, int(round(box_w * sc)), int(round(box_h * sc)))
    if sa is None and sb is None:
        return False
    if sa is None:
        sa = sb
    if sb is None:
        sb = sa

    # Soft matching rim-backlight aura behind character
    if accent_hex:
        ctx.save()
        ctx.translate(cx, cy)
        ctx.scale(1.15 * abs(scale_x), 1.35 * abs(scale_y))
        ctx.translate(-256, -256)
        ctx.set_source_surface(glow_surface(accent_hex), 0, 0)
        ctx.paint_with_alpha(0.32 * alpha)
        ctx.restore()

    def _paint_one(surf: cairo.ImageSurface, x_: float, y_: float, ang_: float, sx_: float, sy_: float, a_: float) -> None:
        if a_ <= 0.008:
            return
        pw = surf.get_width() / sc
        ph = surf.get_height() / sc
        ctx.save()
        ctx.translate(x_, y_)
        ctx.rotate(ang_)
        ctx.scale(sx_, sy_)
        ctx.translate(-pw * 0.5, -ph * 0.5)
        ctx.scale(1.0 / sc, 1.0 / sc)
        ctx.set_source_surface(surf, 0, 0)
        ctx.get_source().set_filter(cairo.FILTER_GOOD)
        ctx.paint_with_alpha(a_)
        ctx.restore()

    # Optional speed-dash afterimage trails (drawn behind main sprite)
    lead_surf = sb if morph >= 0.5 else sa
    lead_sx = (-scale_x if (flip_a and morph < 0.5) else scale_x)
    if lead_surf is not None and afterimages:
        for dx, dy, d_ang, tr_a in afterimages:
            _paint_one(lead_surf, cx + dx, cy + dy, angle + d_ang, lead_sx, scale_y, alpha * tr_a)

    for surf, weight, is_a in ((sa, 1.0 - morph, True), (sb, morph, False)):
        if surf is not None and weight > 0.01:
            sx_use = -scale_x if (flip_a and is_a) else scale_x
            _paint_one(surf, cx, cy, angle, sx_use, scale_y, alpha * weight)
    return True


def _draw_energy_beam(
    ctx: cairo.Context,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    progress: float,
    col_hex: str,
    alpha: float,
    *,
    arc_lift: float = -45.0,
    width: float = 3.2,
) -> None:
    """Draw a glowing curved energy ray shooting from a character's hand/aura to a target."""
    p = float(np.clip(progress, 0.0, 1.0))
    if p <= 0.01 or alpha <= 0.01:
        return
    col = hx(col_hex)
    mx = (x0 + x1) * 0.5
    my = (y0 + y1) * 0.5 + arc_lift

    def bz(s: float) -> tuple[float, float]:
        inv = 1.0 - s
        return (
            inv * inv * x0 + 2.0 * inv * s * mx + s * s * x1,
            inv * inv * y0 + 2.0 * inv * s * my + s * s * y1,
        )

    steps = max(8, int(28 * p))
    # Outer soft beam
    ctx.set_source_rgba(*col, 0.34 * alpha)
    ctx.set_line_width(width * 2.8)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for j in range(steps + 1):
        px, py = bz((j / steps) * p)
        ctx.line_to(px, py) if j else ctx.move_to(px, py)
    ctx.stroke()

    # Crisp luminous core
    ctx.set_source_rgba(1.0, 0.98, 0.94, 0.85 * alpha)
    ctx.set_line_width(width * 0.85)
    for j in range(steps + 1):
        px, py = bz((j / steps) * p)
        ctx.line_to(px, py) if j else ctx.move_to(px, py)
    ctx.stroke()

    # Bright traveling spark head
    hx_, hy_ = bz(p)
    ctx.save()
    ctx.translate(hx_, hy_)
    ctx.scale(0.18, 0.18)
    ctx.translate(-256, -256)
    ctx.set_source_surface(glow_surface(col_hex), 0, 0)
    ctx.paint_with_alpha(0.95 * alpha)
    ctx.restore()
    ctx.set_source_rgba(1.0, 0.99, 0.95, alpha)
    ctx.arc(hx_, hy_, width * 1.15, 0, 2 * math.pi)
    ctx.fill()


def _draw_muted_side_notes(
    ctx: cairo.Context,
    x: float,
    y: float,
    heading: str,
    items: tuple[str, ...],
    u: float,
    a: float,
    accent_hex: str,
    *,
    start_u: float = 0.24,
    align: str = "left",
) -> None:
    """Render quiet, subordinate peripheral side-notes listing same-day / same-batch companion
    conjectures or achievements ("顺便写出来，但是不是重要部分")."""
    k_all = float(smooth((u - start_u) / 0.18))
    if k_all <= 0.01:
        return
    base_a = a * k_all
    accent = hx(accent_hex)
    lh = 25.0
    total_h = 24.0 + len(items) * lh

    # Subtle accent margin hairline (no heavy box!)
    bar_x = (x - 12.0) if align == "left" else (x + 12.0)
    ctx.set_source_rgba(*accent, 0.34 * base_a)
    ctx.set_line_width(1.6)
    ctx.move_to(bar_x, y - 14.0)
    ctx.line_to(bar_x, y - 14.0 + total_h)
    ctx.stroke()

    text(ctx, heading, x, y, 16, accent, 0.62 * base_a, bold=True, align=align)
    for idx, line in enumerate(items):
        ki = float(smooth((u - (start_u + 0.055 * (idx + 1))) / 0.14))
        if ki <= 0.01:
            continue
        text(ctx, line, x, y + 25.0 + idx * lh, 17, hx("#d8d3c8"), 0.56 * a * ki, align=align)


def _draw_dragon_wings_emblem(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, spread: float) -> None:
    """Luminous White-Dragon energy wings halo behind ChatGPT 白龙娘."""
    for side in (-1.0, 1.0):
        for i in range(6):
            fi = i / 5.0
            ang = (-0.54 + 0.24 * i) * spread
            length = (325.0 - 34.0 * i) * (0.45 + 0.55 * spread)
            wid = 46.0 - 4.0 * i
            ctx.save()
            ctx.translate(cx + side * 48.0, cy - 15.0 + i * 14.0)
            ctx.scale(side, 1.0)
            ctx.rotate(ang + 0.05 * math.sin(u * 12.0 + i))
            ctx.move_to(0, 0)
            ctx.curve_to(length * 0.35, -wid, length * 0.78, -wid * 0.65, length, -wid * 0.12)
            ctx.curve_to(length * 0.72, wid * 0.35, length * 0.32, wid * 0.42, 0, 10.0)
            ctx.close_path()
            col = mix(hx("#e8eefc"), hx("#c8b8f5"), fi * 0.55)
            ctx.set_source_rgba(*col, (0.22 + 0.14 * (1.0 - fi)) * a)
            ctx.fill_preserve()
            ctx.set_source_rgba(0.95, 0.97, 1.0, (0.55 - 0.06 * i) * a)
            ctx.set_line_width(1.6)
            ctx.stroke()
            ctx.restore()


def _draw_whale_waves(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, dash: float) -> None:
    """Surging sapphire ocean wave ribbons & speed lines trailing DeepSeek 鲸鱼娘's hydro-dash."""
    for k in range(6):
        ctx.set_source_rgba(0.24, 0.70, 1.0, (0.22 + 0.14 * (k % 2)) * a)
        ctx.set_line_width(3.2 - 0.35 * k)
        for j in range(56):
            f = j / 55.0
            wx = cx - 420 + f * 660 * (0.45 + 0.55 * dash)
            wy = cy + 35 + k * 24 + 24 * math.sin(f * 7.5 - u * 15.0 + k * 0.85)
            ctx.line_to(wx, wy) if j else ctx.move_to(wx, wy)
        ctx.stroke()


def _draw_floating_grimoire(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, open_k: float) -> None:
    """Glowing floating Terracotta-Gold leather grimoire opening right in front of Claude 大小姐's hands."""
    terra = hx("#e58a66")
    ivory = hx("#fff4e4")
    ctx.save()
    ctx.translate(cx, cy + 5.0 * math.sin(u * 9.0))
    ctx.rotate(-0.04 * math.sin(u * 6.0))
    spread = 0.22 + 0.78 * open_k
    pw = 66.0 * spread
    ph = 38.0
    # Warm magic radiance rising from open pages
    ctx.save()
    ctx.translate(0, -8)
    ctx.scale(0.55 * spread, 0.42 * spread)
    ctx.translate(-256, -256)
    ctx.set_source_surface(glow_surface("#ffd588"), 0, 0)
    ctx.paint_with_alpha(0.65 * open_k * a)
    ctx.restore()
    for side in (-1.0, 1.0):
        ctx.save()
        ctx.scale(side, 1.0)
        ctx.move_to(0, 6)
        ctx.curve_to(pw * 0.42, -10, pw * 0.80, -6, pw, 2)
        ctx.line_to(pw * 0.90, ph)
        ctx.curve_to(pw * 0.58, ph - 8, pw * 0.28, ph - 4, 0, ph + 4)
        ctx.close_path()
        ctx.set_source_rgba(*ivory, 0.34 * a)
        ctx.fill_preserve()
        ctx.set_source_rgba(*mix(terra, ivory, 0.45), 0.95 * a)
        ctx.set_line_width(2.0)
        ctx.stroke()
        ctx.set_source_rgba(*ivory, 0.55 * a)
        ctx.set_line_width(1.0)
        for ln in range(3):
            ly = 10 + ln * 8
            ctx.move_to(8, ly)
            ctx.line_to(pw * 0.76, ly - 2)
            ctx.stroke()
        ctx.restore()
    # Turning luminous page flicking across spine
    flip = (u * 3.4) % 1.0
    if open_k > 0.3:
        fx = pw * math.cos(flip * math.pi)
        fy = -12.0 * math.sin(flip * math.pi)
        ctx.set_source_rgba(1.0, 0.94, 0.82, 0.75 * math.sin(flip * math.pi) * a)
        ctx.set_line_width(1.6)
        ctx.move_to(0, 6)
        ctx.curve_to(fx * 0.5, fy, fx * 0.85, fy * 0.6, fx, 4)
        ctx.stroke()
    ctx.restore()


def _draw_claude_sunburst_emblem(ctx: cairo.Context, cx: float, cy: float, u: float, a: float, open_k: float) -> None:
    """Warm Terracotta-Orange 12-ray sunburst halo rotating behind Claude 大小姐."""
    terra = hx("#d97757")
    ivory = hx("#fff4e4")
    ctx.save()
    ctx.translate(cx, cy - 28)
    ctx.rotate(u * 0.55)
    for i in range(12):
        th = i * 2 * math.pi / 12.0
        r0 = 42.0
        r1 = (175.0 if i % 2 == 0 else 128.0) * (0.65 + 0.35 * open_k)
        ctx.set_source_rgba(*mix(terra, ivory, 0.35 if i % 2 == 0 else 0.1), (0.85 if i % 2 == 0 else 0.55) * a)
        ctx.set_line_width(6.5 if i % 2 == 0 else 4.0)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(r0 * math.cos(th), r0 * math.sin(th))
        ctx.line_to(r1 * math.cos(th), r1 * math.sin(th))
        ctx.stroke()
    ctx.restore()


def draw_cutscene(
    ctx: cairo.Context,
    t: float,
    cs: dict,
    spec: RenderSpec,
) -> float:
    """Render a center-stage animated mini-cutscene if `t` falls inside `cs`."""
    t0, t1 = cs["t0"], cs["t1"]
    if not (t0 <= t <= t1):
        return 0.0
    dur = max(0.1, t1 - t0)
    u = (t - t0) / dur  # 0..1 progress through cutscene
    fade_in = float(smooth(u / 0.13))
    fade_out = 1.0 - float(smooth((u - 0.87) / 0.13))
    a = fade_in * fade_out
    if a <= 0.005:
        return 0.0

    W, H = spec.logical_w, spec.logical_h
    sc = spec.scale
    cx, cy = W * 0.50, H * 0.49
    kind = cs["kind"]
    accent = hx(cs["accent"])

    # 1. Cinematic dark backdrop veil + radial spotlight
    ctx.set_source_rgba(0.024, 0.021, 0.019, 0.89 * a)
    ctx.paint()

    ctx.save()
    ctx.translate(cx, cy)
    aura_sc = 1.75 + 0.30 * math.sin(u * math.pi)
    ctx.scale(aura_sc * 1.4, aura_sc)
    ctx.translate(-256, -256)
    ctx.set_source_surface(glow_surface(cs["accent"]), 0, 0)
    ctx.paint_with_alpha(0.36 * a)
    ctx.restore()

    # =========================================================================
    # 2. Domain-specific animated character action + subordinate side notes
    # =========================================================================
    if kind == "chatgpt_awaken":
        # Action: White Dragon ascends gracefully, projecting luminous wing feathers and
        # casting real floating dialogue prompt cards outward from her hands into the world!
        spread = float(smooth((u - 0.05) / 0.36))
        surge = float(smooth((u - 0.36) / 0.28))

        # Orbiting prompt stardust
        rng = np.random.default_rng(20221130)
        n_p = 84
        angs = rng.uniform(0, 2 * math.pi, n_p)
        rads = rng.uniform(150, 760, n_p)
        spds = rng.uniform(0.35, 1.25, n_p)
        for ang, rad, spd in zip(angs, rads, spds):
            r_now = rad * (0.42 + 0.78 * spread)
            th = ang + u * spd * 1.8
            px, py = cx + r_now * math.cos(th), cy + r_now * 0.56 * math.sin(th)
            ctx.set_source_rgba(0.94, 0.96, 1.0, (0.24 + 0.62 * surge) * a)
            ctx.arc(px, py, 2.0 + 2.4 * (rad / 760.0), 0, 2 * math.pi)
            ctx.fill()

        # Expanding awakening shockwave rings
        for k in range(3):
            rk = ((u * 1.55 - 0.17 * k) % 1.0)
            if u > 0.17 * k:
                ctx.set_source_rgba(*mix(accent, np.array([1.0, 1.0, 1.0]), 0.4), (1.0 - rk) * 0.55 * a)
                ctx.set_line_width(2.4)
                ctx.arc(cx, cy, 70 + 620 * rk, 0, 2 * math.pi)
                ctx.stroke()

        # Character ascending & spreading wings
        char_x = cx
        char_y = H * (0.545 - 0.072 * spread) - 6.0 * math.sin(u * 6.5)
        char_ang = 0.032 * math.sin(u * 5.0) * spread
        char_sc = 0.84 + 0.19 * spread + 0.02 * math.sin(u * 9.0)
        _draw_dragon_wings_emblem(ctx, char_x, char_y - 26, u, a * (0.18 + 0.24 * spread), spread)

        # Floating dialogue prompt cards cast outward from ChatGPT's hands!
        prompts = (
            (-420, -145, "“帮我写一段快排代码”", 0.16),
            (415, -135, "“用通俗的话解释量子纠缠”", 0.22),
            (-475, 20, "“为科幻小说写一段开场”", 0.28),
            (470, 35, "“帮我润色这封英文邮件”", 0.34),
            (-395, 165, "“总结这份二十页的报告”", 0.40),
            (395, 175, "“写一首关于宇宙的诗”", 0.46),
        )
        for ox, oy, ptxt, p_u in prompts:
            pk = float(smooth((u - p_u) / 0.20))
            if pk <= 0.01:
                continue
            hand_x = char_x + (70.0 if ox > 0 else -70.0)
            hand_y = char_y - 18.0
            tx = char_x + ox * (0.28 + 0.72 * pk)
            ty = char_y + oy * (0.28 + 0.72 * pk) - 8.0 * math.sin(u * 5.0 + p_u * 10.0)
            _draw_energy_beam(ctx, hand_x, hand_y, tx, ty, pk, "#c9d6ff", 0.55 * (1.0 - 0.55 * pk) * a, arc_lift=-28.0, width=2.2)
            tw = measure_advance(ctx, ptxt, SERIF, 20, bold=False) + 26.0
            ctx.set_source_rgba(0.08, 0.10, 0.16, 0.68 * pk * a)
            ctx.rectangle(tx - tw * 0.5, ty - 19, tw, 34)
            ctx.fill()
            ctx.set_source_rgba(0.78, 0.84, 1.0, 0.60 * pk * a)
            ctx.set_line_width(1.2)
            ctx.rectangle(tx - tw * 0.5, ty - 19, tw, 34)
            ctx.stroke()
            text(ctx, ptxt, tx, ty + 4, 20, hx("#eef2ff"), 0.90 * pk * a, align="center")

        _draw_animated_sprite(
            ctx, "chatgpt_awaken.png", "chatgpt_awaken.png",
            char_x, char_y, 470, 515, 0.0, a, sc,
            angle=char_ang, scale_x=char_sc, scale_y=char_sc, accent_hex=cs["accent"],
        )

        # Live accelerating user counter: 0 -> 1,000,000
        cnt_k = float(smooth((u - 0.20) / 0.46))
        users = int(round(1_000_000 * (cnt_k ** 1.8)))
        gt_u = glow_text(f"{users:,} 用户", 74, "#fff4d8", True, sc)
        paint_glow_text(ctx, gt_u, (W - gt_u[1]) * 0.5, H * 0.81 - gt_u[3], a * float(smooth((u - 0.16) / 0.14)))
        text(ctx, "上线仅 5 天破百万 · 两个月破亿 · 大模型时代正式引爆", W * 0.5, H * 0.87, 28, hx("#e8edf8"), 0.90 * a, align="center")

        _draw_muted_side_notes(
            ctx, W * 0.045, H * 0.72, "同期波澜 · 2022–2023",
            ("· Stable Diffusion 开源普及", "· Whisper 多语种语音开源", "· 三个月后 LLaMA 开源萌芽"),
            u, a, cs["accent"], start_u=0.30,
        )

    elif kind == "deepseek_r1":
        # Action: DeepSeek Whale-girl crouches -> high-speed hydro-dash WITH cyan afterimages
        # -> PHYSICALLY SMASHES the $60 compute barrier (squash/stretch + recoil!) -> victory bounce!
        hit_u = 0.46
        wall_x = W * 0.67
        post = float(smooth((u - hit_u) / 0.34))

        if u < 0.16:
            # Anticipation crouch before lunge
            c_k = float(smooth(u / 0.16))
            char_x = W * (0.26 - 0.035 * c_k)
            char_y = H * (0.495 + 0.022 * c_k)
            char_ang = -0.07 * c_k
            sx_, sy_ = 1.0 + 0.06 * c_k, 1.0 - 0.07 * c_k
            morph = 0.0
            trails = ()
            dash_k = 0.15 * c_k
        elif u < hit_u:
            # High-speed hydro-dash right into the $60 wall!
            d_k = float(smooth((u - 0.16) / (hit_u - 0.16)))
            rush = d_k ** 1.45
            char_x = mix(W * 0.225, wall_x - 115.0, rush)
            char_y = H * (0.517 - 0.042 * math.sin(d_k * math.pi))
            char_ang = 0.17 * d_k
            sx_, sy_ = 1.0 + 0.09 * d_k, 1.0 - 0.06 * d_k
            morph = 0.0
            trails = (
                (-48.0 * d_k, 4.0, -0.02, 0.30),
                (-98.0 * d_k, 9.0, -0.04, 0.18),
                (-150.0 * d_k, 14.0, -0.06, 0.09),
            )
            dash_k = 0.2 + 0.8 * rush
            # Horizontal cyan hydro speed-lines slicing across background
            rng_s = np.random.default_rng(77)
            for _ in range(18):
                ly = rng_s.uniform(H * 0.20, H * 0.72)
                lx = (rng_s.uniform(0, W) - u * 2400.0) % W
                llen = rng_s.uniform(90, 260)
                ctx.set_source_rgba(0.42, 0.85, 1.0, 0.36 * d_k * a)
                ctx.set_line_width(2.0)
                ctx.move_to(lx, ly)
                ctx.line_to(lx + llen, ly)
                ctx.stroke()
        else:
            # Impact squash recoil -> spring back to left-center -> celebratory victory hop!
            dt_hit = (u - hit_u) / (1.0 - hit_u)
            rebound = float(smooth(dt_hit / 0.32))
            hop = abs(math.sin(dt_hit * 3.2 * math.pi)) * math.exp(-dt_hit * 2.8) * 34.0
            impact_sq = math.exp(-dt_hit * 14.0)
            char_x = mix(wall_x - 115.0, W * 0.34, rebound)
            char_y = H * 0.488 - hop
            char_ang = 0.14 * impact_sq + 0.045 * math.sin(dt_hit * 8.0) * rebound
            sx_ = 1.0 - 0.14 * impact_sq + 0.04 * rebound
            sy_ = 1.0 + 0.13 * impact_sq + 0.04 * rebound
            morph = float(smooth((dt_hit - 0.06) / 0.18))
            trails = ()
            dash_k = 1.0

        _draw_whale_waves(ctx, char_x + 40, char_y + 10, u, a * 0.42, dash_k)
        _draw_animated_sprite(
            ctx, "deepseek_dive.png", "deepseek_strike.png",
            char_x, char_y, 460, 525, morph, a, sc,
            angle=char_ang, scale_x=sx_, scale_y=sy_, accent_hex=cs["accent"], afterimages=trails,
        )

        if u < hit_u:
            # High-cost closed wall vibrating slightly as she approaches
            vib = 3.0 * math.sin(u * 90.0) if u > 0.36 else 0.0
            ctx.set_source_rgba(0.95, 0.38, 0.28, 0.24 * a)
            ctx.rectangle(wall_x - 24 + vib, H * 0.22, 48, H * 0.50)
            ctx.fill()
            ctx.set_source_rgba(1.0, 0.55, 0.42, 0.92 * a)
            ctx.set_line_width(3.0)
            ctx.rectangle(wall_x - 24 + vib, H * 0.22, 48, H * 0.50)
            ctx.stroke()
            text(ctx, "$60", wall_x + 48, H * 0.44, 62, hx("#ff8a75"), a, bold=True)
            text(ctx, "闭源高价算力墙", wall_x + 48, H * 0.51, 28, hx("#f0c6bc"), 0.88 * a)
        else:
            # Shattering wall shards + ocean splash droplets flying outward!
            rng = np.random.default_rng(20250120)
            for k_sh in range(54):
                sx0 = wall_x + rng.uniform(-22, 22)
                sy0 = rng.uniform(H * 0.22, H * 0.72)
                vx = rng.uniform(190, 840)
                vy = rng.uniform(-350, 340)
                sz = rng.uniform(9, 32)
                px = sx0 + vx * post
                py = sy0 + vy * post + 260 * post * post
                sh_a = max(0.0, 1.0 - post * 1.12) * a
                ctx.save()
                ctx.translate(px, py)
                ctx.rotate(post * rng.uniform(-6, 6))
                if k_sh % 3 == 0:
                    ctx.set_source_rgba(0.65, 0.92, 1.0, 0.85 * sh_a)
                    ctx.arc(0, 0, sz * 0.28, 0, 2 * math.pi)
                    ctx.fill()
                else:
                    ctx.set_source_rgba(0.42, 0.84, 1.0, 0.85 * sh_a)
                    ctx.rectangle(-sz * 0.5, -sz * 0.25, sz, sz * 0.5)
                    ctx.fill()
                ctx.restore()
            ctx.set_source_rgba(0.48, 0.88, 1.0, max(0.0, 1.0 - post) * 0.9 * a)
            ctx.set_line_width(5.0)
            ctx.arc(wall_x, cy, 30 + 680 * post, 0, 2 * math.pi)
            ctx.stroke()
            if u < hit_u + 0.08:
                fl_k = 1.0 - (u - hit_u) / 0.08
                ctx.set_source_rgba(0.75, 0.94, 1.0, 0.38 * fl_k * a)
                ctx.paint()
            gt_p = glow_text("$2.19 · 开源破壁", 74, "#6ad2ff", True, sc)
            paint_glow_text(ctx, gt_p, W * 0.54 - gt_p[1] * 0.12, H * 0.48 - gt_p[3], a * float(smooth(post / 0.32)))
            text(ctx, "国产开源推理模型登顶全球榜单 · 推理成本骤降 96%", W * 0.5, H * 0.84, 29, hx("#d4efff"), 0.92 * a, align="center")

        _draw_muted_side_notes(
            ctx, W * 0.045, H * 0.72, "同期涟漪 · 2025.01",
            ("· DeepSeek-V3 训练仅约 558 万美元", "· 登顶美区 App Store 免费总榜", "· 一周后英伟达单日蒸发 5890 亿"),
            u, a, cs["accent"], start_u=0.52,
        )

    elif kind == "gemini_imo":
        # Action: Gemini glides & tilts toward each IMO problem P1..P5, shooting heterochromia
        # starlight rays from her hands directly into each ring to ignite 7/7 gold -> victory hop!
        probs = []
        for k in range(6):
            ang = math.pi * (1.10 - 0.24 * k)
            probs.append((cx + 505 * math.cos(ang), cy + 68 - 255 * math.sin(ang)))

        # Compute active problem focus so Gemini visibly leans & shifts toward each ring she solves!
        focus_x, focus_tilt = 0.0, 0.0
        for k in range(5):
            u_s = 0.10 + 0.105 * k
            act = math.exp(-((u - (u_s + 0.05)) / 0.065) ** 2)
            dx_p = (probs[k][0] - cx) / 505.0
            focus_x += dx_p * 52.0 * act
            focus_tilt += dx_p * 0.095 * act

        gold_k = float(smooth((u - 0.62) / 0.16))
        win_hop = abs(math.sin(max(0.0, u - 0.62) * 7.5)) * math.exp(-max(0.0, u - 0.62) * 3.2) * 28.0
        win_sq = math.sin(max(0.0, u - 0.62) * 15.0) * math.exp(-max(0.0, u - 0.62) * 5.0) * 0.045
        char_x = cx + focus_x * (1.0 - gold_k)
        char_y = H * 0.478 - win_hop - 5.0 * math.sin(u * 5.5)
        char_ang = focus_tilt * (1.0 - gold_k) + 0.03 * math.sin(u * 9.0) * gold_k
        morph = float(smooth((u - 0.34) / 0.14))

        # Golden IMO medal laurel wreath blooming behind Gemini at 35/42!
        if gold_k > 0.02:
            ctx.save()
            ctx.translate(char_x, char_y - 18)
            for side in (-1.0, 1.0):
                for leaf in range(7):
                    th = (0.35 + 0.28 * leaf) * gold_k
                    lx = side * 215.0 * math.sin(th)
                    ly = 135.0 * math.cos(th) - 25.0
                    ctx.save()
                    ctx.translate(lx, ly)
                    ctx.rotate(side * (-th + 0.55))
                    ctx.set_source_rgba(*hx(GOLD_HEX), 0.38 * gold_k * a)
                    ctx.scale(1.0, 0.45)
                    ctx.arc(0, 0, 22.0 * gold_k, 0, 2 * math.pi)
                    ctx.fill()
                    ctx.restore()
            ctx.restore()

        # Starlight proof beams fired from Gemini's hands directly to each IMO ring P1..P5!
        for k, (px, py) in enumerate(probs):
            solved = k < 5
            u_fire = 0.10 + 0.105 * k
            if solved:
                beam_p = float(smooth((u - u_fire) / 0.095))
                beam_fade = 1.0 - float(smooth((u - (u_fire + 0.13)) / 0.11))
                col_b = "#56b8ff" if k % 2 == 0 else "#c084fc"
                hand_x = char_x + (56.0 if px > char_x else -56.0)
                hand_y = char_y - 24.0
                _draw_energy_beam(ctx, hand_x, hand_y, px, py, beam_p, col_b, 0.90 * beam_fade * a, arc_lift=-32.0)

        _draw_animated_sprite(
            ctx, "gemini_think.png", "gemini_star.png",
            char_x, char_y, 460, 515, morph, a, sc,
            angle=char_ang, scale_x=0.95 + 0.07 * gold_k - win_sq, scale_y=0.95 + 0.07 * gold_k + win_sq,
            accent_hex=cs["accent"],
        )

        # Draw 6 IMO problem medallions lighting up as her beams hit them
        for k, (px, py) in enumerate(probs):
            solved = k < 5
            lit = float(smooth((u - (0.16 + 0.105 * k)) / 0.10)) if solved else 0.0
            col = mix(hx("#6378a8"), hx(GOLD_HEX), lit)
            ctx.set_source_rgba(*col, (0.35 + 0.65 * lit) * a)
            ctx.set_line_width(2.6 + 1.0 * lit)
            ctx.new_sub_path()
            ctx.arc(px, py, 34 + 3 * math.sin(lit * math.pi), 0, 2 * math.pi)
            ctx.stroke()
            if lit > 0.05:
                ctx.save()
                ctx.translate(px, py)
                ctx.scale(0.34 * lit, 0.34 * lit)
                ctx.translate(-256, -256)
                ctx.set_source_surface(glow_surface(GOLD_HEX), 0, 0)
                ctx.paint_with_alpha(0.78 * lit * a)
                ctx.restore()
            text(ctx, f"P{k + 1}", px, py + 9, 26, col, (0.55 + 0.45 * lit) * a, bold=True, align="center")
            if lit > 0.25:
                text(ctx, "7/7", px, py + 58, 22, hx(GOLD_HEX), lit * a, bold=True, align="center")

        gt_g = glow_text("35 / 42 · IMO 官方认证金牌", 64, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt_g, (W - gt_g[1]) * 0.5, H * 0.82 - gt_g[3], gold_k * a)
        text(ctx, "4.5 小时自然语言直出证明 · 首次达到国际数学奥赛官方金牌标准", W * 0.5, H * 0.88, 27, hx("#d8d4ff"), 0.88 * gold_k * a, align="center")

        _draw_muted_side_notes(
            ctx, W * 0.045, H * 0.72, "同期竞赛突破 · 2025",
            ("· OpenAI 同届实验模型亦达金牌线", "· 较 2024 AlphaProof 28→35 跃升", "· 两个月后 ICPC 决赛解出 10/12 题"),
            u, a, cs["accent"], start_u=0.35,
        )

    elif kind == "gemini_genome":
        # Action: Gemini flies horizontally across the 3D DNA double helix right alongside the
        # cyan laser scanning beam, weaving and locking A/T/C/G base-pair rings as she passes!
        flight = float(smooth((u - 0.06) / 0.68))
        settle = float(smooth((u - 0.70) / 0.18))
        char_x = W * (0.20 + 0.34 * flight)
        char_y = H * (0.475 + 0.022 * math.sin(flight * 2.0 * math.pi))
        char_ang = (0.095 * math.sin(flight * math.pi)) * (1.0 - settle)
        scan_x = min(W * 0.94, char_x + 150.0 + 180.0 * settle)
        morph = float(smooth((u - 0.58) / 0.16))

        # Full-widescreen 3D rotating DNA double helix; base-pairs illuminate brightly once scanned!
        n_bp = 56
        bases = ("A-T", "G-C", "C-G", "T-A")
        for i in range(n_bp):
            f = i / (n_bp - 1)
            x = W * (0.06 + 0.88 * f)
            ph = f * 5.2 * math.pi - u * 6.8
            amp = 132.0
            y1 = cy + amp * math.sin(ph)
            y2 = cy - amp * math.sin(ph)
            z = math.cos(ph)
            scanned = float(smooth((scan_x - x) / 60.0))
            near = max(0.0, 1.0 - abs(x - scan_x) / 110.0)
            col_bp = mix(hx("#3a5a8a") if i % 2 == 0 else hx("#6e4fa8"), hx("#68ecff"), 0.55 * scanned + 0.45 * near)
            ctx.set_source_rgba(*col_bp, (0.16 + 0.34 * scanned + 0.35 * near) * a)
            ctx.set_line_width(1.8 + 1.2 * scanned + 2.0 * near)
            ctx.move_to(x, y1)
            ctx.line_to(x, y2)
            ctx.stroke()
            for yy, zv in ((y1, z), (y2, -z)):
                ctx.set_source_rgba(*col_bp, (0.32 + 0.45 * max(0.0, zv) + 0.22 * near) * a)
                ctx.arc(x, yy, 4.0 + 2.8 * max(0.0, zv) + 2.5 * near, 0, 2 * math.pi)
                ctx.fill()
            if near > 0.55 and i % 4 == 0:
                text(ctx, bases[i % 4], x, min(y1, y2) - 14, 15, hx("#a8f4ff"), near * 0.85 * a, font=LATIN, align="center")

        # Laser scanner beam tethered to Gemini's outstretched hand!
        ctx.set_source_rgba(0.45, 0.94, 1.0, 0.62 * a)
        ctx.set_line_width(2.4)
        ctx.move_to(scan_x, H * 0.19)
        ctx.line_to(scan_x, H * 0.74)
        ctx.stroke()
        _draw_energy_beam(ctx, char_x + 48, char_y - 26, scan_x, cy, 1.0 - 0.5 * settle, "#68e8ff", 0.75 * (1.0 - settle) * a, arc_lift=-18.0, width=2.4)

        trails = (
            (-42.0 * (1.0 - settle), 4.0, -0.02, 0.22 * (1.0 - settle)),
            (-86.0 * (1.0 - settle), 8.0, -0.04, 0.11 * (1.0 - settle)),
        )
        _draw_animated_sprite(
            ctx, "gemini_think.png", "gemini_star.png",
            char_x, char_y, 445, 510, morph, a, sc,
            angle=char_ang, scale_x=0.95 + 0.06 * settle, scale_y=0.95 + 0.06 * settle,
            flip_a=True, accent_hex=cs["accent"], afterimages=trails,
        )

        gt_d = glow_text("1,000,000 DNA 碱基", 68, "#7ce8ff", True, sc)
        paint_glow_text(ctx, gt_d, (W - gt_d[1]) * 0.5, H * 0.81 - gt_d[3], a * float(smooth((u - 0.16) / 0.16)))
        text(ctx, "AlphaGenome 登上《Nature》· AI 进入生命密码高精度预测时代", W * 0.5, H * 0.87, 28, hx("#d6eeff"), 0.90 * a, align="center")

        _draw_muted_side_notes(
            ctx, W * 0.045, H * 0.72, "同期生命科学 · 2026.01",
            ("· 26 项变异评估中 25 项达标/领先", "· 承接 AlphaFold 2/3 结构主线", "· 从蛋白折叠迈向全基因组调控"),
            u, a, cs["accent"], start_u=0.28,
        )

    elif kind == "chatgpt_ns":
        # Action: White Dragon dives tilted into raging blue turbulent vortices, then ascends upright
        # at u=0.42 unleashing a golden radial laminar pulse that visibly flattens turbulence into order!
        pulse_u = 0.42
        tame = float(smooth((u - pulse_u) / 0.30))
        dive_k = float(smooth(u / pulse_u))
        pulse_r = max(0.0, (u - pulse_u) / 0.45)

        # Velocity streamlines shifting from turbulent vortices to golden laminar order as shockwave passes!
        vortices = [(W * 0.25, H * 0.42, 1.0), (W * 0.74, H * 0.46, -1.0), (W * 0.50, H * 0.58, 0.8)]
        for row in range(16):
            y_base = H * (0.18 + 0.56 * row / 15.0)
            col_s = mix(hx("#5c98e8"), hx("#f6d99c"), tame)
            ctx.set_source_rgba(*col_s, (0.28 + 0.34 * tame) * a)
            ctx.set_line_width(1.6 + 1.0 * tame)
            for j in range(64):
                x = W * (0.04 + 0.92 * j / 63.0)
                dist_c = math.hypot(x - cx, y_base - cy)
                local_tame = float(smooth((pulse_r * 1050.0 - dist_c) / 220.0)) if u >= pulse_u else 0.0
                dy = 0.0
                for vx, vy, sgn in vortices:
                    dx_, dy_ = x - vx, y_base - vy
                    r2 = dx_ * dx_ + dy_ * dy_ + 9000.0
                    dy += sgn * 84000.0 * math.sin(math.atan2(dy_, dx_) * 2.0 + u * 9.5) / r2
                y = y_base + (1.0 - local_tame) * dy * 1.9 + local_tame * 12.0 * math.sin(x * 0.008 - u * 7.5)
                ctx.line_to(x, y) if j else ctx.move_to(x, y)
            ctx.stroke()

        # Swirling blue vortex arcs before taming
        if tame < 0.95:
            va = (1.0 - tame) * 0.48 * a
            for vx, vy, sgn in vortices:
                for ring in range(2):
                    r_v = 48.0 + 36.0 * ring
                    th0 = u * 8.0 * sgn + ring * 2.1
                    ctx.set_source_rgba(0.45, 0.72, 1.0, va)
                    ctx.set_line_width(2.0)
                    ctx.new_sub_path()
                    ctx.arc(vx, vy, r_v, th0, th0 + 3.6)
                    ctx.stroke()

        # Golden radial laminar pulse wave exploding outward from ChatGPT!
        if 0.0 < pulse_r < 1.0:
            ctx.set_source_rgba(*hx("#ffe7a8"), (1.0 - pulse_r) * 0.85 * a)
            ctx.set_line_width(5.0 * (1.0 - 0.6 * pulse_r))
            ctx.arc(cx, H * 0.46, 55.0 + 980.0 * pulse_r, 0, 2 * math.pi)
            ctx.stroke()

        # Character plunging into turbulence -> ascending serenely upright as golden order returns!
        if u < pulse_u:
            char_x = mix(W * 0.42, cx, dive_k)
            char_y = H * (0.515 - 0.015 * dive_k) + 6.0 * math.sin(u * 26.0) * (1.0 - 0.4 * dive_k)
            char_ang = -0.13 * (1.0 - 0.25 * dive_k) + 0.03 * math.sin(u * 20.0)
            trails = ((-32.0, 6.0, -0.03, 0.22),)
        else:
            char_x = cx
            char_y = H * (0.500 - 0.045 * tame) - 6.0 * math.sin(u * 5.0)
            char_ang = -0.09 * (1.0 - tame)
            trails = ()

        pose_turn = float(smooth((u - 0.39) / 0.14))
        _draw_dragon_wings_emblem(ctx, char_x, char_y - 24, u, a * (0.14 + 0.24 * tame), 0.45 + 0.55 * tame)
        _draw_animated_sprite(
            ctx, "chatgpt_vortex.png", "chatgpt_awaken.png",
            char_x, char_y, 475, 515, pose_turn, a, sc,
            angle=char_ang, scale_x=0.93 + 0.10 * tame, scale_y=0.93 + 0.10 * tame,
            accent_hex=cs["accent"], afterimages=trails,
        )

        eq_a = float(smooth((u - 0.36) / 0.20)) * a
        set_font(ctx, MATH_FONT, bold=False, size=48)
        eq = "∂u/∂t + (u·∇)u = −∇p + νΔu + f"
        ew = measure_advance(ctx, eq, MATH_FONT, 48, bold=False)
        ctx.set_source_rgba(*hx("#fff2d0"), eq_a)
        ctx.move_to((W - ew) * 0.5, H * 0.80)
        draw_text_runs(ctx, eq, MATH_FONT, 48, bold=False)
        text(ctx, "千禧年难题破冰（带光滑外力项 · 克雷研究所评审中）", W * 0.5, H * 0.865, 27, hx("#efe3c6"), 0.90 * eq_a, align="center")

        _draw_muted_side_notes(
            ctx, W * 0.045, H * 0.72, "同期前沿进展 · 2026.08–09",
            ("· OpenAI 十项 Lean 数学研究进展", "· GPT-6 Astra 与全双工语音上线", "· 次月即公布 722 篇手稿（目录 719 篇）"),
            u, a, cs["accent"], start_u=0.32,
        )

    elif kind == "claude_riemann":
        # Action: Terracotta-Orange Miss Claude levitates serenely while a floating glowing grimoire
        # opens in front of her hands — shooting a left beam climbing Re(s)=1/2 to ignite every
        # Riemann zero, and a right emerald-gold beam feeding 17M lines of Lean 4 verification!
        open_k = float(smooth((u - 0.06) / 0.28))
        morph = float(smooth((u - 0.30) / 0.14))
        ascend = float(smooth((u - 0.12) / 0.65))

        char_x = cx
        char_y = H * (0.498 - 0.032 * ascend) - 5.0 * math.sin(u * 4.5)
        char_ang = 0.024 * math.sin(u * 4.0)
        tome_x, tome_y = char_x, char_y + 18.0

        # Left stage: Complex plane critical strip + Re(s) = 1/2 + zeros igniting via beam from Claude's tome!
        lx0, lxw = W * 0.06, W * 0.24
        lmid = lx0 + lxw * 0.5
        ctx.set_source_rgba(0.85, 0.47, 0.34, 0.14 * a)
        ctx.rectangle(lx0 + lxw * 0.2, H * 0.19, lxw * 0.6, H * 0.51)
        ctx.fill()
        ctx.set_source_rgba(*hx("#f4b678"), 0.85 * a)
        ctx.set_line_width(2.4)
        ctx.move_to(lmid, H * 0.19)
        ctx.line_to(lmid, H * 0.70)
        ctx.stroke()
        text(ctx, "Re(s) = ½", lmid, H * 0.17, 23, hx("#ffd59e"), 0.92 * a, font=MATH_FONT, align="center")

        zeros = (14.13, 21.02, 25.01, 30.42, 32.94, 37.59, 40.92, 43.33, 48.01)
        active_zy = H * 0.67
        for zi, zv in enumerate(zeros):
            zk = float(smooth((u - (0.14 + 0.065 * zi)) / 0.09))
            zy = H * (0.67 - 0.43 * zi / (len(zeros) - 1))
            if zk > 0.01:
                active_zy = zy
                ctx.set_source_rgba(*hx("#ffd978"), zk * a)
                ctx.arc(lmid, zy, 5.5, 0, 2 * math.pi)
                ctx.fill()
                ctx.set_source_rgba(*hx("#d97757"), (1.0 - 0.5 * zk) * zk * a)
                ctx.set_line_width(1.8)
                ctx.arc(lmid, zy, 8.0 + 18.0 * zk, 0, 2 * math.pi)
                ctx.stroke()
                text(ctx, f"½ + {zv:.2f}i", lmid + 18, zy + 7, 19, hx("#ffe8c8"), 0.82 * zk * a, font=LATIN)

        # Right stage: Cascading Lean 4 formal verification stream (17,000,000 lines!)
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
        scroll = u * 220.0
        line_h = 34.0
        span_h = len(lean_lines) * line_h
        for li in range(len(lean_lines)):
            txt = lean_lines[li]
            ly = H * 0.21 + ((li * line_h - scroll) % span_h)
            edge = float(smooth((ly - H * 0.20) / 40.0)) * (1.0 - float(smooth((ly - (H * 0.21 + span_h - 46.0)) / 44.0)))
            is_ok = txt.startswith("✓") or "#check" in txt
            col_l = hx("#7ce8a4") if is_ok else hx("#f2cfb0")
            text(ctx, txt, rx0, ly, 19, col_l, (0.88 if is_ok else 0.58) * edge * a, font=LATIN)
        lines_done = int(round(17_000_000 * float(smooth((u - 0.16) / 0.54))))
        text(ctx, f"{lines_done:,} 行 Lean 4", rx0, H * 0.69, 27, hx("#7ce8a4"), 0.95 * a, bold=True)
        text(ctx, "Lean FRO & Mathlib 核验通过", rx0, H * 0.73, 20, hx("#e8d5c2"), 0.85 * a)

        # Twin synchronized energy streams from Claude's floating grimoire -> zeros (left) & Lean (right)!
        beam_k = float(smooth((u - 0.14) / 0.14)) * (1.0 - 0.35 * float(smooth((u - 0.78) / 0.16)))
        _draw_energy_beam(ctx, tome_x - 36, tome_y, lmid, active_zy, beam_k, "#f4a261", 0.78 * a, arc_lift=-40.0, width=2.8)
        _draw_energy_beam(ctx, tome_x + 36, tome_y, rx0 - 12, H * 0.44 + 45.0 * math.sin(u * 6.0), beam_k, "#7ce8a4", 0.72 * a, arc_lift=-35.0, width=2.6)

        _draw_claude_sunburst_emblem(ctx, char_x, char_y - 16, u, a * 0.24, open_k)
        _draw_animated_sprite(
            ctx, "claude_open.png", "claude_riemann.png",
            char_x, char_y, 460, 515, morph, a, sc,
            angle=char_ang, scale_x=0.94 + 0.08 * morph, scale_y=0.94 + 0.08 * morph,
            accent_hex=cs["accent"],
        )
        # Floating open terracotta-gold grimoire levitating right at Claude's hands!
        _draw_floating_grimoire(ctx, tome_x, tome_y - 14, u, a * open_k, open_k)

        gt_r = glow_text("ζ(½ + it) = 0", 60, "#ffd99a", True, sc)
        paint_glow_text(ctx, gt_r, (W - gt_r[1]) * 0.5, H * 0.815 - gt_r[3], a * float(smooth((u - 0.28) / 0.18)))
        text(ctx, "Alpöge × Claude · 困扰数学界 167 年的千禧难题迎来形式化证明（学界审读中）", W * 0.5, H * 0.875, 26, hx("#f7e5d2"), 0.90 * a, align="center")

        _draw_muted_side_notes(
            ctx, W * 0.045, H * 0.755, "同期附带成果 · 2026.11",
            ("· 同批附带广义黎曼猜想（GRH）", "· 11.24 Valiant 猜想 VP≠VNP（Claude 70 页）"),
            u, a, cs["accent"], start_u=0.34,
        )

    elif kind == "chatgpt_bsd":
        # Action: White Dragon glides gracefully along a luminous golden elliptic curve y^2 = x^3 - x + 1,
        # firing golden chord-and-tangent rays from her hand to lock rational points P, Q, P+Q into place!
        # Subtle muted sidebar quietly lists the companion Dec 19 & Dec 12-14 conjectures!
        trace = float(smooth((u - 0.06) / 0.56))
        climax = float(smooth((u - 0.58) / 0.18))

        # Elliptic curve y^2 = x^3 - x + 1 cleanly framed on left wing beside ChatGPT
        ec_cx, ec_cy = W * 0.23, H * 0.48
        ec_sx, ec_sy = 122.0, 88.0
        xs_ec = np.linspace(-1.3247, 2.05, 160)
        ys_ec = np.sqrt(np.maximum(0.0, xs_ec ** 3 - xs_ec + 1.0))

        # Subtle coordinate axes for the elliptic curve
        ctx.set_source_rgba(0.95, 0.84, 0.55, 0.20 * a)
        ctx.set_line_width(1.2)
        ctx.move_to(ec_cx - 210, ec_cy)
        ctx.line_to(ec_cx + 285, ec_cy)
        ctx.move_to(ec_cx, ec_cy - 205)
        ctx.line_to(ec_cx, ec_cy + 205)
        ctx.stroke()

        # Draw upper & lower branches progressively as White Dragon weaves the curve!
        n_draw = max(2, int(len(xs_ec) * trace))
        for sgn in (-1.0, 1.0):
            ctx.set_source_rgba(*hx("#f6d98c"), 0.88 * a)
            ctx.set_line_width(3.0)
            for j in range(n_draw):
                px = ec_cx + float(xs_ec[j]) * ec_sx
                py = ec_cy + sgn * float(ys_ec[j]) * ec_sy
                ctx.line_to(px, py) if j else ctx.move_to(px, py)
            ctx.stroke()

        # Rational points P, Q, P+Q on y^2 = x^3 - x + 1 (exact integer/rational solutions: (-1,1), (0,1), (1,1), (3,5)...)
        pts_math = [(-1.0, 1.0, "P"), (0.0, 1.0, "Q"), (1.0, -1.0, "P+Q"), (1.68, 2.02, "2P")]
        pts_px = [(ec_cx + xv * ec_sx, ec_cy - yv * ec_sy, lbl) for xv, yv, lbl in pts_math]

        # Character gliding along the elliptic-curve wave -> hovering upright at center!
        char_x = mix(W * 0.40, W * 0.49, trace)
        char_y = H * (0.505 - 0.038 * climax) - 8.0 * math.sin(u * 5.5)
        char_ang = -0.07 * math.sin(trace * math.pi) * (1.0 - climax)
        pose_turn = float(smooth((u - 0.44) / 0.16))

        # Golden chord line connecting P -> Q -> R and ray fired from ChatGPT's hand!
        for pi, (px, py, plbl) in enumerate(pts_px):
            pk = float(smooth((u - (0.14 + 0.11 * pi)) / 0.11))
            if pk <= 0.01:
                continue
            beam_fade = 1.0 - float(smooth((u - (0.25 + 0.11 * pi)) / 0.14))
            _draw_energy_beam(ctx, char_x - 54, char_y - 22, px, py, pk, "#f6d98c", 0.78 * beam_fade * a, arc_lift=-30.0, width=2.4)
            ctx.save()
            ctx.translate(px, py)
            ctx.scale(0.24 * pk, 0.24 * pk)
            ctx.translate(-256, -256)
            ctx.set_source_surface(glow_surface(GOLD_HEX), 0, 0)
            ctx.paint_with_alpha(0.85 * pk * a)
            ctx.restore()
            ctx.set_source_rgba(1.0, 0.97, 0.88, pk * a)
            ctx.arc(px, py, 6.0, 0, 2 * math.pi)
            ctx.fill()
            text(ctx, plbl, px, py - 16, 20, hx("#ffe8aa"), 0.92 * pk * a, font=LATIN, bold=True, align="center")

        # Chord connecting P -> Q -> (1, 1) -> vertical drop to P+Q = (1, -1)
        ch_k = float(smooth((u - 0.36) / 0.16))
        if ch_k > 0.01:
            p0, p1, p2 = pts_px[0], pts_px[1], pts_px[2]
            ctx.set_source_rgba(1.0, 0.90, 0.62, 0.55 * ch_k * a)
            ctx.set_line_width(1.8)
            ctx.move_to(p0[0] - 40, p0[1])
            ctx.line_to(mix(p0[0], p2[0] + 45, ch_k), p0[1])
            ctx.stroke()
            ctx.set_source_rgba(1.0, 0.90, 0.62, 0.48 * ch_k * a)
            ctx.set_dash([5, 5])
            ctx.move_to(p2[0], p0[1])
            ctx.line_to(p2[0], mix(p0[1], p2[1], ch_k))
            ctx.stroke()
            ctx.set_dash([])

        _draw_dragon_wings_emblem(ctx, char_x, char_y - 24, u, a * (0.16 + 0.22 * climax), 0.50 + 0.50 * climax)
        _draw_animated_sprite(
            ctx, "chatgpt_vortex.png", "chatgpt_awaken.png",
            char_x, char_y, 465, 515, pose_turn, a, sc,
            angle=char_ang, scale_x=0.94 + 0.08 * climax, scale_y=0.94 + 0.08 * climax,
            accent_hex=cs["accent"],
        )

        # Main BSD Rank Conjecture hero equation
        gt_b = glow_text("rank E(ℚ) = ord L(E, 1)", 58, "#ffe296", True, sc)
        paint_glow_text(ctx, gt_b, (W - gt_b[1]) * 0.5, H * 0.81 - gt_b[3], a * float(smooth((u - 0.28) / 0.18)))
        text(ctx, "OpenAI Family 386 · 893 页预印本与 Lean 4（领导系数与同行评审仍在进行）", W * 0.5, H * 0.872, 26, hx("#f5ebd4"), 0.90 * a, align="center")

        # Quiet subordinate sidebar listing the companion Dec 19 & same-week conjectures!
        _draw_muted_side_notes(
            ctx, W * 0.695, H * 0.29, "同日附带手稿 · 2026.12.19",
            (
                "· Tate–Shafarevich 群有限性（602 页）",
                "· 椭圆曲线与对称幂黎曼猜想（985 页）",
                "· 有限域曲面上的 Tate 猜想",
                "· 全局函数域完整 BSD 公式",
                "· 当周同期：abc / Schanuel / Beal 猜想",
            ),
            u, a, cs["accent"], start_u=0.26,
        )

    # 3. Sleek cinema letterbox bars & top header badge
    bar_h = 62.0 * float(smooth(u / 0.15)) * (1.0 - float(smooth((u - 0.85) / 0.15)))
    ctx.set_source_rgba(0.015, 0.014, 0.013, 0.96 * a)
    ctx.rectangle(0, 0, W, bar_h)
    ctx.fill()
    ctx.rectangle(0, H - bar_h, W, bar_h)
    ctx.fill()
    ctx.set_source_rgba(*accent, 0.45 * a)
    ctx.set_line_width(1.2)
    ctx.move_to(0, bar_h)
    ctx.line_to(W, bar_h)
    ctx.stroke()
    ctx.move_to(0, H - bar_h)
    ctx.line_to(W, H - bar_h)
    ctx.stroke()

    badge = cs["badge"]
    bw = measure_advance(ctx, badge, SERIF, 21, bold=True) + 24
    bx = (W - bw) * 0.5
    by = bar_h + 18.0
    ctx.set_source_rgba(0.05, 0.04, 0.04, 0.80 * a)
    ctx.rectangle(bx, by, bw, 31)
    ctx.fill()
    ctx.set_source_rgba(*accent, 0.90 * a)
    ctx.set_line_width(1.4)
    ctx.rectangle(bx, by, bw, 31)
    ctx.stroke()
    text(ctx, badge, W * 0.5, by + 22, 21, accent, a, bold=True, align="center")
    gt_t = glow_text(cs["title"], 45, "#fff4e2", True, sc)
    paint_glow_text(ctx, gt_t, (W - gt_t[1]) * 0.5, by + 80 - gt_t[3], a)

    return a
