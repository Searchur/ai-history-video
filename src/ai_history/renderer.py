"""Procedural frame renderer and cover generator for AI History."""

from __future__ import annotations

import datetime
from functools import lru_cache
import math
import re

import cairo
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import COLD_HEX, GOLD_HEX, LATIN, MATH_FONT, PAL, SERIF, WIN, RenderSpec, hx, mix, smooth
from .fonts import measure_advance, set_font
from .cutscenes import draw_cutscene, load_character_sprite
from .data_loader import (
    DAYS_SINCE_GPT35,
    GPT35,
    GRID,
    STORY_END,
    STORY_END_DATE,
    STORY_START_YEAR,
    clock_str,
    countdown_days,
    math_titles,
    winter_amount,
)
from .formulas import draw_formulas
from .graphics import (
    ERAS,
    background,
    claude_portrait_surface,
    era_surface,
    glow_surface,
    glow_text,
    has_claude_pose,
    paint_glow_text,
    photo_surface,
    streak_surface,
    surf_alpha,
    surf_from,
    text,
)
from .timeline import (
    BEATS,
    CD_FROM,
    CLOSING,
    CLOSING_T0,
    CLOSING_TS,
    CUTSCENES,
    EXCUSE,
    FADE,
    FLASH_SRC,
    INJECT,
    KEEP,
    KEYS,
    LANDMARKS,
    OVERVIEW,
    PACE_SPEED,
    PACING_UNIT,
    PHOTO_SPAN,
    QUESTION_T,
    STOP,
    WALL,
    I,
    data,
    flash_layout,
    has_img,
    story,
)
from .viz import VS, viz_draw


def palette_weights(T: float) -> dict:
    cold = winter_amount(T)
    mono = float(1 - smooth((T - 2012.74) / 0.22))
    return dict(mono=mono * (1 - cold), cold=cold, warm=1.0)


def pal_color(key: str, T: float) -> np.ndarray:
    w = palette_weights(T)
    c = hx(PAL["warm"][key])
    c = mix(c, hx(PAL["mono"][key]), w["mono"])
    return mix(c, hx(PAL["cold"][key]), w["cold"])


def camera(T: float, ov: float, spec: RenderSpec) -> dict:
    lay = spec.layout
    W, H = spec.logical_w, spec.logical_h
    x_left_base, x_head_base = lay["x_left"], lay["x_head"] * W
    y_top_base, y_base_base = lay["y_top"] * H, lay["y_base"] * H
    end_knot = max(STORY_END, 2026.97)
    c = float(
        np.interp(
            T,
            [1943, 1968, 1985, 2000, 2012, 2018, 2022, 2024, 2025.5, end_knot],
            [90, 70, 45, 30, 16, 9, 5, 3, 2, 1.35],
        )
    )
    c = mix(c, 6.0, ov)
    x_head = min(x_head_base, x_left_base + (x_head_base - x_left_base) * (T - 1943.0) / 25.0)
    x_head = mix(x_head, 0.90 * W, ov)
    i = min(int(np.searchsorted(GRID, T)), len(GRID) - 1)
    floor = float(np.interp(T, [1943, 1965, 1990], [125, 100, 60]))
    m = max(floor, float(data()["run_max"][i]))
    p = mix(float(np.interp(T, [1943, 2000, 2012, 2020, end_knot], [1.0, 1.0, 1.15, 1.35, 1.6])), 1.6, ov)
    return dict(
        T=T,
        c=c,
        x_head=x_head,
        m=m,
        p=p,
        D=math.log1p(max(T - 1943.0, 1e-3) / c),
        x_left=mix(x_left_base, lay["x_left_ov"], ov),
        y_top=mix(y_top_base, lay["y_top_ov"] * H, ov),
        y_base=mix(y_base_base, lay["y_base_ov"] * H, ov),
    )


def sx(cam: dict, t):
    u = np.log1p(np.maximum(cam["T"] - np.asarray(t, float), 0.0) / cam["c"]) / cam["D"]
    return cam["x_head"] - (cam["x_head"] - cam["x_left"]) * u


def sy(cam: dict, v):
    return cam["y_base"] - (cam["y_base"] - cam["y_top"]) * (np.maximum(np.asarray(v, float), 0.0) / cam["m"]) ** cam["p"]


def line_y(cam: dict, t):
    return sy(cam, I(t))


def sample_ts(cam: dict, t0: float, n: int = 360) -> np.ndarray:
    T, c, D = cam["T"], cam["c"], cam["D"]
    u0 = math.log1p(max(T - t0, 0.0) / c) / D
    return T - c * np.expm1(np.linspace(u0, 0.0, n) * D)


def _wrap(s: str, n: int) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9½.%·'’\-+/≠]+|\s|.", s)
    width = lambda tok: sum(0.55 if ord(c) < 0x2E80 else 1.0 for c in tok)
    out, cur = [], []
    for tok in tokens:
        cur.append(tok)
        if sum(width(x) for x in cur) > n and len(cur) > 1 and tok not in "，。、；：」）！？":
            brk = max((i for i, x in enumerate(cur[:-1]) if x in "，、；：。"), default=-1)
            ok = brk >= 0 and sum(width(x) for x in cur[: brk + 1]) >= 0.25 * n
            if not ok:
                brk = max((i for i, x in enumerate(cur[:-1]) if x == " "), default=-1)
                ok = brk >= 0 and sum(width(x) for x in cur[: brk + 1]) >= 0.5 * n
            if ok:
                out.append("".join(cur[: brk + 1]).rstrip())
                cur = [x for x in cur[brk + 1 :] if not (x.isspace() and not out[-1])]
            else:
                out.append("".join(cur[:-1]).rstrip())
                cur = [] if tok.isspace() else [tok]
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def wrap(s: str, n: int) -> list[str]:
    lines = _wrap(s, n)
    k = n
    while len(lines) > 1 and len(lines[-1].strip()) <= 2 and k > 8:
        k -= 1
        lines = _wrap(s, k)
    return lines


def ruler_layout(cam: dict) -> tuple[list[tuple[float, float, float]], list[tuple[float, str, float, int]]]:
    """Continuous, strictly-nested hierarchical timeline ruler & labels (zero greedy pops/jumps).

    Returns:
        ticks:  list of (x, tick_height, alpha) fine vernier scale notches
        labels: list of (x, label_text, alpha, font_size) smooth cross-faded calendar labels
    """
    T = cam["T"]
    xl, xh = cam["x_left"], cam["x_head"]
    span = xh - xl
    if span < 10.0:
        return [], []
    end_yr = STORY_END_DATE.year + 1

    # 1. Continuous precision ruler notches (1-year + 2022+ monthly) with smooth density fade
    ticks: list[tuple[float, float, float]] = []
    for y in range(1945, end_yr + 1):
        ty = float(y)
        if ty > T:
            break
        x = float(sx(cam, ty))
        if x < xl - 2.0:
            continue
        edge_a = float(smooth((x - xl + 6.0) / 24.0)) * float(smooth((xh - x + 4.0) / 16.0))
        if y % 10 == 0:
            ticks.append((x, 10.0, 0.58 * edge_a))
        elif y % 5 == 0:
            gap5 = abs(x - float(sx(cam, max(1943.0, ty - 5.0))))
            a = float(smooth((gap5 - 12.0) / 16.0)) * 0.44 * edge_a
            if a > 0.02:
                ticks.append((x, 7.5, a))
        else:
            gap1 = abs(x - float(sx(cam, max(1943.0, ty - 1.0))))
            a = float(smooth((gap1 - 8.0) / 14.0)) * 0.30 * edge_a
            if a > 0.02:
                ticks.append((x, 5.0, a))

    for y in range(2022, end_yr + 1):
        for m in range(2, 13):
            ty = y + (m - 1) / 12.0
            if ty > T:
                break
            x = float(sx(cam, ty))
            if x < xl - 2.0:
                continue
            gap_m = abs(x - float(sx(cam, ty - 1.0 / 12.0)))
            edge_a = float(smooth((x - xl + 6.0) / 24.0)) * float(smooth((xh - x + 2.0) / 12.0))
            a = float(smooth((gap_m - 6.0) / 10.0)) * (0.38 if m == 7 else 0.22) * edge_a
            if a > 0.02:
                ticks.append((x, 6.5 if m == 7 else 4.0, a))

    # 2. Strictly nested calendar labels whose alpha is a pure smooth function of exact clearance
    labels: list[tuple[float, str, float, int]] = []

    def add_label(
        ty: float,
        lab: str,
        min_gap: float,
        fade_w: float,
        base_a: float,
        size: int,
        step_l: float,
        step_r: float | None = None,
    ) -> None:
        if ty > T:
            return
        x = float(sx(cam, ty))
        if x < xl - 8.0:
            return
        sr = step_l if step_r is None else step_r
        cl_l = abs(x - float(sx(cam, max(1943.0, ty - step_l)))) if ty - step_l >= 1943.0 else 999.0
        cl_r = abs(float(sx(cam, min(T, ty + sr))) - x) if ty + sr <= T else 999.0
        px_per_yr = span / (cam["D"] * (cam["c"] + max(0.0, T - ty)))
        gap = min(cl_l, min(cl_r, sr * px_per_yr))
        edge_l = float(smooth((x - xl + 20.0) / 28.0))
        edge_r = float(smooth((xh - x + 10.0) / 28.0))
        space_a = 1.0 if min_gap <= 0.0 else float(smooth((gap - min_gap) / fade_w))
        a = base_a * space_a * edge_l * edge_r
        if a > 0.03:
            labels.append((x, lab, a, size))

    # Tier 0: 20-year anchors (1960, 1980, 2000, 2020) — permanently stable, never collide
    for y in range(1960, end_yr + 1, 20):
        add_label(float(y), str(y), 0.0, 1.0, 0.85, 22, 20.0)
    # Tier 1: Odd decades (1950, 1970, 1990, 2010) — exact midpoints of Tier 0
    for y in range(1950, end_yr + 1, 20):
        add_label(float(y), str(y), 66.0, 28.0, 0.78, 22, 10.0)
    # Tier 2a: 5-year midpoints before 2020 (1945, 1955, ..., 2015)
    for y in range(1945, 2020, 10):
        add_label(float(y), str(y), 74.0, 28.0, 0.68, 21, 5.0)
    # Tier 2b: 2024 & 2026 anchors (checked against 2020 / 2026 so 2024 stays steady as 2022 fades)
    add_label(2024.0, "2024", 66.0, 28.0, 0.78, 22, 4.0, 2.0)
    for y in range(2026, end_yr + 1, 2):
        add_label(float(y), str(y), 66.0, 28.0, 0.78, 22, 2.0, 2.0)
    # Tier 3a: 2022 (exact midpoint between 2020 and 2024)
    add_label(2022.0, "2022", 68.0, 28.0, 0.72, 21, 2.0, 2.0)
    # Tier 3b: Odd years after 2020 (2021, 2023, 2025, ...)
    for y in range(2021, end_yr + 1, 2):
        add_label(float(y), str(y), 76.0, 28.0, 0.66, 21, 1.0, 1.0)
    # Tier 4: Mid-year (YYYY.07) from 2023 onward
    for y in range(2023, end_yr + 1):
        add_label(y + 0.5, f"{y}.07", 66.0, 26.0, 0.62, 20, 0.5, 0.5)
    # Tier 5: Quarters (YYYY.04, YYYY.10) from 2024 onward
    for y in range(2024, end_yr + 1):
        for m in (4, 10):
            add_label(y + (m - 1) / 12.0, f"{y}.{m:02d}", 80.0, 28.0, 0.56, 19, 0.25, 0.25)

    return ticks, labels


# Fixed priority tiers for curve KEEP labels so higher-priority anchors stay rock-steady
# and secondary labels smoothly cross-fade out instead of popping in reverse-order cascades.
_KEEP_PRIORITY = {
    "图灵测试": 1, "第一次寒冬": 1, "反向传播": 1, "深蓝": 1, "AlexNet": 1,
    "AlphaGo": 1, "Transformer": 1, "GPT-3": 1, "ChatGPT": 1, "DeepSeek-R1": 1,
    "AlphaGenome": 1, "Navier–Stokes": 1, "黎曼猜想": 1,
    "达特茅斯会议": 2, "感知机": 2, "第二次寒冬": 2, "AlphaFold 2": 2,
    "GPT-4": 2, "o1": 2, "奥数金牌": 2, "人形机器人": 2, "万亿开源": 2, "BSD 猜想": 2,
    "GPT-4o": 3, "编程智能体": 3,
}


@lru_cache(maxsize=1)
def _keep_items() -> list[tuple[int, int, float, str, float | None]]:
    items = []
    for idx, (ty, name) in enumerate(KEEP):
        matched_close = None
        for bt in BEATS:
            if abs(bt["year"] - ty) < 0.05:
                matched_close = float(bt["close"])
                break
        items.append((_KEEP_PRIORITY.get(name, 3), idx, ty, name, matched_close))
    items.sort(key=lambda r: (r[0], r[1]))
    return items


@lru_cache(maxsize=8)
def _overview_landmark_layout(orient: str) -> list[tuple[str, float, float, float]]:
    """Precompute stable resting offsets (kind, dy_offset, wn, wd) for overview LANDMARKS once
    on the final overview camera so labels NEVER jump tiers or flip sides during zoom-out."""
    spec = RenderSpec(orient=orient, res="1080p", fps=30, hdr=False)
    cam_f = camera(STORY_END, 1.0, spec)
    W, H = spec.logical_w, spec.logical_h

    tmp = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    c = cairo.Context(tmp)

    # Seed obstacle boxes with the bottom axis region, the top-right clock region,
    # and sampled points along the glowing curve so overview labels never overlap them.
    clock_h = spec.layout["clock_y"] + 16.0
    boxes: list[tuple[float, float, float, float]] = [
        (0.0, cam_f["y_base"] + 34.0, float(W), float(H)),
        (float(W) - 620.0, 0.0, float(W), clock_h),
    ]
    ts_curve = sample_ts(cam_f, 1943.0, 260)
    xs_c, ys_c = sx(cam_f, ts_curve), line_y(cam_f, ts_curve)
    for cx, cy in zip(xs_c, ys_c):
        boxes.append((float(cx) - 10.0, float(cy) - 10.0, float(cx) + 10.0, float(cy) + 10.0))

    def free(bx):
        if bx[0] < 14.0 or bx[2] > W - 14.0 or bx[1] < 24.0:
            return False
        return all(bx[2] + 8 < o[0] or o[2] + 8 < bx[0] or bx[3] + 6 < o[1] or o[3] + 6 < bx[1] for o in boxes)

    def overlap_area(bx):
        pen = 0.0
        if bx[0] < 14.0:
            pen += (14.0 - bx[0]) * 50.0
        if bx[2] > W - 14.0:
            pen += (bx[2] - (W - 14.0)) * 50.0
        if bx[1] < 24.0:
            pen += (24.0 - bx[1]) * 50.0
        return pen + sum(
            max(0.0, min(bx[2], o[2]) - max(bx[0], o[0])) * max(0.0, min(bx[3], o[3]) - max(bx[1], o[1]))
            for o in boxes
        )

    plan: list[tuple[str, float, float, float]] = []
    for li, (ty, dl, name) in enumerate(LANDMARKS):
        x, y = float(sx(cam_f, ty)), float(line_y(cam_f, ty))
        dyx = abs(
            (float(line_y(cam_f, ty)) - float(line_y(cam_f, max(1943.0, ty - 0.05))))
            / (float(sx(cam_f, ty)) - float(sx(cam_f, max(1943.0, ty - 0.05))) + 1e-6)
        )
        wn = measure_advance(c, name, SERIF, 24, bold=False)
        wd = measure_advance(c, dl, SERIF, 20, bold=False)
        cands = []
        if li == len(LANDMARKS) - 1 and x + 28.0 + wn + wd + 14.0 < W - 12.0:
            w_ = wn + wd + 24.0
            cands.append(("right", 8.0, (x + 26.0, y - 18.0, x + 26.0 + w_, y + 14.0)))
        if dyx <= 1.2:
            for tier in range(16):
                dy = -64.0 - 62.0 * tier
                ly = y + dy
                w_ = max(wn, wd) + 10.0
                cands.append(("up", dy, (x - w_ / 2, ly - 48.0, x + w_ / 2, ly + 8.0)))
        for row in range(14):
            # Alternate upward and downward slight offsets when placing on the left of the steep climb
            dy = 8.0 + (34.0 * ((row + 1) // 2) if row % 2 == 1 else -34.0 * (row // 2))
            ly = y + dy
            w_ = wn + wd + 24.0
            cands.append(("left", dy, (x - 32.0 - w_, ly - 26.0, x - 32.0, ly + 6.0)))
        for kind, dy, bx in cands:
            if free(bx):
                chosen = (kind, dy, bx)
                break
        else:
            chosen = min(cands, key=lambda item: overlap_area(item[2]))
        boxes.append(chosen[2])
        plan.append((chosen[0], chosen[1], wn, wd))
    return plan


def draw_window_text(ctx: cairo.Context, bt: dict, a: float, T: float) -> float:
    cream = pal_color("cream", T)
    text(ctx, bt["title"], WIN["x"] + 14, WIN["title_y"], 33, cream, a, bold=True)
    y0 = WIN["desc_y"]
    if bt.get("first"):
        for ln in wrap(bt["first"], 14):
            text(ctx, ln, WIN["x"] + 14, y0, 31, hx(GOLD_HEX), a, bold=True)
            y0 += 43
        y0 += 4
    lines = wrap(bt["desc"], 15)[:3]
    for k, ln in enumerate(lines):
        text(ctx, ln, WIN["x"] + 14, y0 + k * 40, 29, cream, 0.92 * a)
    y = y0 + len(lines) * 40
    if bt.get("story"):
        sl = bt["story"].split("\n")[:2] if "\n" in bt["story"] else wrap(bt["story"], 17)[:2]
        for k, ln in enumerate(sl):
            text(ctx, ln, WIN["x"] + 14, y + 16 + k * 34, 24, cream, 0.62 * a)
        y += 16 + 34 * len(sl)
    if bt.get("fore"):
        text(ctx, bt["fore"], WIN["x"] + 14, y + 12, 25, hx(GOLD_HEX), 0.88 * a)
        y += 46
    return y


def _draw_miss_claude(ctx: cairo.Context, bt: dict, t: float, ov: float, spec: RenderSpec, cd_on: bool) -> float:
    """Render Miss Claude (Claude小姐) smoothly into the right side during major breakthroughs.
    Returns her effective alpha (0..1) so surrounding layout can smoothly yield without snapping."""
    if not spec.show_claude:
        return 0.0
    pose = bt.get("claude")
    if not has_claude_pose(pose) or ov > 0.5:
        return 0.0
    # Fade in smoothly slightly after the window opens; stay radiant through burst; fade out cleanly on close
    t_in = bt["open"] + 0.15
    t_out = bt["close"] - 0.15
    if not (t_in - 0.1 <= t <= t_out + 0.45):
        return 0.0
    a = float(smooth((t - t_in) / 0.55)) * (1 - float(smooth((t - t_out) / 0.40))) * (1 - ov)
    if a <= 0.01:
        return 0.0

    sc = spec.scale
    bx, by, bw, bh = spec.layout["claude_box"]
    if cd_on:
        by += 75
        bh = int(bh * 0.88)
    # Slightly more compact height when post-ChatGPT flashes may scroll below
    if bt["year"] > 2024.5 and spec.orient == "landscape":
        bh = min(bh, 485)

    surf = claude_portrait_surface(pose, int(round(bw * sc)), int(round(bh * sc)))
    if surf is None:
        return 0.0
    pw_l = surf.get_width() / sc
    ph_l = surf.get_height() / sc

    # Gentle floating breath & burst radiance
    dtb = t - bt["at"]
    burst_glow = max(0.0, 1.0 - abs(dtb) / 1.1) if -0.2 <= dtb <= 1.2 else 0.0
    rise = (1.0 - float(smooth((t - t_in) / 0.7))) * 22.0
    bob = 4.5 * math.sin(t * 1.45)
    cx = bx + (bw - pw_l) * 0.5
    cy = by + rise + bob

    # Soft golden atmospheric aura behind Miss Claude
    aura_col = "#ffd978" if pose == "riemann" else "#f6c97a"
    aura_sc = (0.95 if pose == "riemann" else 0.78) + 0.35 * burst_glow
    ctx.save()
    ctx.translate(cx + pw_l * 0.5, cy + ph_l * 0.45)
    ctx.scale(aura_sc, aura_sc)
    ctx.translate(-256, -256)
    ctx.set_source_surface(glow_surface(aura_col), 0, 0)
    ctx.paint_with_alpha((0.26 + 0.34 * burst_glow) * a)
    ctx.restore()

    # Native 4K pixel blit of Miss Claude portrait
    ctx.save()
    ctx.translate(cx, cy)
    ctx.scale(1.0 / sc, 1.0 / sc)
    ctx.set_source_surface(surf, 0, 0)
    ctx.get_source().set_filter(cairo.FILTER_GOOD)
    ctx.paint_with_alpha(0.95 * a)
    ctx.restore()

    # Refined golden tag pill beneath her portrait (e.g. "Claude × 黎曼猜想")
    tag = bt.get("claude_tag")
    if tag:
        gold = hx(GOLD_HEX)
        tw, th = measure_advance(ctx, tag, SERIF, 20, bold=True) + 22, 30
        tx = cx + pw_l * 0.5 - tw * 0.5
        ty = cy + ph_l - 34
        ctx.set_source_rgba(0.05, 0.04, 0.03, 0.78 * a)
        ctx.rectangle(tx, ty, tw, th); ctx.fill()
        ctx.set_source_rgba(*gold, (0.68 + 0.32 * burst_glow) * a)
        ctx.set_line_width(1.2)
        ctx.rectangle(tx, ty, tw, th); ctx.stroke()
        text(ctx, tag, tx + 11, ty + 22, 20, gold, a, bold=True)
    return a


def _render_frame(t: float, spec: RenderSpec, hide_closing: bool = False) -> cairo.ImageSurface:
    frame_refs: list = []
    T = story(t)
    ov = float(smooth((t - OVERVIEW[0]) / (OVERVIEW[1] - OVERVIEW[0])))
    cam = camera(T, ov, spec)
    W, H = spec.logical_w, spec.logical_h
    sc = spec.scale

    s = cairo.ImageSurface(cairo.FORMAT_ARGB32, spec.w, spec.h)
    ctx = cairo.Context(s)
    pw = palette_weights(T)
    intro = float(smooth(t / 0.25))
    cd_on = CD_FROM <= T < GPT35 - 1e-4 and ov < 0.5 and not (STOP[0] <= t < STOP[1] + 0.2)

    # 1. Native-resolution backdrop & era texture (1:1 device pixels)
    ctx.set_source_surface(background("warm", spec.w, spec.h), 0, 0); ctx.paint()
    if pw["mono"] > 0.01:
        ctx.set_source_surface(background("mono", spec.w, spec.h), 0, 0); ctx.paint_with_alpha(pw["mono"])
    if pw["cold"] > 0.01:
        ctx.set_source_surface(background("cold", spec.w, spec.h), 0, 0); ctx.paint_with_alpha(pw["cold"])
    palname = "cold" if pw["cold"] > 0.5 else ("mono" if pw["mono"] > 0.5 else "warm")
    for a, b, name, op, bl, fb in ERAS:
        k = float(smooth((T - a) / 1.5) * (1 - smooth((T - b) / 1.5))) * (1 - ov)
        if k > 0.01:
            ctx.set_source_surface(era_surface(name, op, bl, fb, palname, spec.w, spec.h), 0, 0)
            ctx.paint_with_alpha(k)

    # Switch to logical 1080p coordinate space (Cairo scales every vector natively to 4K!)
    ctx.scale(sc, sc)
    light = 1 - 0.78 * winter_amount(T)
    draw_formulas(ctx, t, ov, spec)

    # 2. Snow during AI winters
    if pw["cold"] > 0.02:
        rng = np.random.default_rng(11)
        n = 220
        x0, y0 = rng.uniform(0, W, n), rng.uniform(0, H, n)
        sp, sz, dr = rng.uniform(25, 70, n), rng.choice([1.2, 1.8, 2.8], n, p=[0.6, 0.3, 0.1]), rng.uniform(0, 6.28, n)
        for x, y, r_ in zip(x0 + 14 * np.sin(t * 0.6 + dr), (y0 + sp * t) % H, sz):
            ctx.set_source_rgba(0.91, 0.93, 0.97, 0.55 * pw["cold"]); ctx.arc(x, y, r_, 0, 6.283); ctx.fill()

    # 3. Speed lines after ChatGPT
    spd = float(smooth((T - 2022.93) / 2.5)) * (1 - ov)
    if spd > 0.01:
        rng = np.random.default_rng(3)
        n = int(10 + 50 * spd)
        ys_, ln_, v_, ph_ = rng.uniform(0.1 * H, 0.9 * H, 60), rng.uniform(60, 320, 60), rng.uniform(900, 3200, 60), rng.uniform(0, W + 400, 60)
        for i in range(n):
            x = (ph_[i] - v_[i] * (0.4 + spd) * t) % (W + 400) - 200
            ctx.set_source_rgba(1, 0.93, 0.78, 0.10 + 0.18 * spd); ctx.set_line_width(1.2)
            ctx.move_to(x, ys_[i]); ctx.line_to(x + ln_[i] * (0.5 + spd), ys_[i]); ctx.stroke()

    # 4. The glowing timeline curve
    has_line = T > 1943.2
    if has_line:
        ts = sample_ts(cam, 1943.0, 420)
        xs, ys = sx(cam, ts), line_y(cam, ts)
        q = 3  # 640x360 logical glow buffer -> fast smooth Gaussian bloom
        gs = cairo.ImageSurface(cairo.FORMAT_ARGB32, W // q, H // q)
        gc = cairo.Context(gs); gc.scale(1.0 / q, 1.0 / q)
        gc.set_source_rgba(1, 1, 1, light); gc.set_line_width(10)
        gc.move_to(xs[0], ys[0])
        for x, y in zip(xs[1:], ys[1:]):
            gc.line_to(x, y)
        gc.stroke()
        A = surf_alpha(gs)
        G = np.clip(0.55 * gaussian_filter(A, 2.0) + 0.45 * gaussian_filter(A, 7.0) * 1.6, 0, 1) * intro
        gsurf = surf_from(pal_color("glow", T), G, dither=False, refs=frame_refs)
        ctx.save(); ctx.scale(q, q); ctx.set_source_surface(gsurf, 0, 0)
        ctx.get_source().set_filter(cairo.FILTER_BILINEAR); ctx.paint(); ctx.restore()

        base = mix(hx("#f2c98a"), np.array([0.86, 0.85, 0.83]), 0.6 * pw["mono"])
        for j in range(0, len(ts) - 1, 12):
            e = min(len(ts) - 1, j + 13)
            tm = ts[(j + e) // 2]
            age = float(np.clip(1 - (T - tm) / 40, 0.3, 1))
            c = mix(base, hx(COLD_HEX), 0.8 * winter_amount(tm))
            ctx.set_source_rgba(*c, (0.5 + 0.5 * age) * intro); ctx.set_line_width(3.4)
            ctx.move_to(xs[j], ys[j])
            for x, y in zip(xs[j + 1 : e + 1], ys[j + 1 : e + 1]):
                ctx.line_to(x, y)
            ctx.stroke()
        for r in data()["rows"]:
            if r["w"] < 4 or r["t"] > T or r["t"] < 1943:
                continue
            ctx.set_source_rgba(*pal_color("core", T), 0.8 * intro)
            ctx.arc(float(sx(cam, r["t"])), float(line_y(cam, r["t"])), 2.0 + 0.3 * max(r["w"], 0), 0, 6.283); ctx.fill()
        hxp, hyp = float(xs[-1]), float(ys[-1])
    else:
        hxp, hyp = cam["x_left"], cam["y_base"]

    # 5. The glowing head & breakthrough particle bursts
    boost = 0.0
    for bt in BEATS:
        if not bt.get("setback") and 0 <= t - bt["at"] < 1.2:
            boost = max(boost, 1 - (t - bt["at"]) / 1.2)
    gl = glow_surface("#ffd978" if pw["cold"] < 0.5 else "#cfe0f2")
    head_sc = 0.9 + 0.8 * boost
    pulse = 0.75 + 0.25 * math.sin(t * 3.0) if not has_line else 1.0
    ctx.save(); ctx.translate(hxp, hyp); ctx.scale(head_sc, head_sc); ctx.translate(-256, -256)
    ctx.set_source_surface(gl, 0, 0); ctx.paint_with_alpha(min(1.0, (0.35 + 0.65 * light + 0.5 * boost) * intro * pulse)); ctx.restore()
    ctx.set_source_surface(streak_surface("#ffd978"), hxp - 450, hyp - 12); ctx.paint_with_alpha(light * intro)
    ctx.set_source_rgba(1, 0.98, 0.94, intro); ctx.arc(hxp, hyp, 7 + 3 * boost, 0, 6.283); ctx.fill()
    if boost > 0:
        ctx.set_source_rgba(1, 0.92, 0.75, 0.8 * boost); ctx.set_line_width(2.5)
        ctx.arc(hxp, hyp, 20 + 160 * (1 - boost), 0, 6.283); ctx.stroke()

    for bt in BEATS:
        dtb = t - bt["at"]
        if not bt.get("major") or not (0 <= dtb < 1.8):
            continue
        rng = np.random.default_rng(int(bt["at"] * 10))
        mj = bt["major"]
        n = int(min(180, 40 + 0.65 * mj))
        ang = rng.uniform(0, 6.283, n)
        spd_p = rng.uniform(260, 900, n) * (0.6 + 0.5 * min(1.0, mj / 150))
        size_p = rng.uniform(0.10, 0.24, n)
        f = 1 - math.exp(-dtb * 2.6)
        fade = 1 - float(smooth(dtb / 1.8))
        gl_p = glow_surface("#ffe2a6")
        for a_, v_, sz in zip(ang, spd_p, size_p):
            px, py = hxp + math.cos(a_) * v_ * f * 0.6, hyp + math.sin(a_) * v_ * f * 0.6 + 120 * dtb * dtb
            ctx.save(); ctx.translate(px, py); ctx.scale(sz, sz); ctx.translate(-256, -256)
            ctx.set_source_surface(gl_p, 0, 0); ctx.paint_with_alpha(0.9 * fade); ctx.restore()
            ctx.set_source_rgba(1, 0.97, 0.88, fade); ctx.arc(px, py, 2.0 + 12 * sz, 0, 6.283); ctx.fill()
        ctx.set_source_rgba(1, 0.9, 0.7, 0.7 * fade); ctx.set_line_width(4)
        ctx.arc(hxp, hyp, 30 + min(860, 160 + 2.6 * mj) * f, 0, 6.283); ctx.stroke()
        if dtb < 0.12:
            ctx.set_source_rgba(1, 0.96, 0.86, (0.1 + 0.2 * min(1.0, mj / 150)) * (1 - dtb / 0.12)); ctx.paint()

    # 6. Echo arcs from foundational nodes
    for bt in BEATS:
        if not bt.get("echo") or not has_line or ov > 0.5:
            continue
        for k_, (ty0, lab0) in enumerate(bt["echo"]):
            de = t - (bt["at"] - 1.3) - 0.12 * k_
            if not (0 <= de < 5.2):
                continue
            x0, y0 = float(sx(cam, ty0)), float(line_y(cam, ty0))
            fade = 1 - float(smooth((de - 4.2) / 1.0))
            lit = float(smooth(de / 0.3)) * fade
            ctx.save(); ctx.translate(x0, y0); sc_ = 0.42 + 0.08 * math.sin(de * 6); ctx.scale(sc_, sc_); ctx.translate(-256, -256)
            ctx.set_source_surface(glow_surface("#ffd978"), 0, 0); ctx.paint_with_alpha(0.95 * lit); ctx.restore()
            rr_ = 10 + 34 * ((de * 1.1) % 1.0)
            ctx.set_source_rgba(*hx(GOLD_HEX), (1 - ((de * 1.1) % 1.0)) * lit); ctx.set_line_width(2)
            ctx.arc(x0, y0, rr_, 0, 6.283); ctx.stroke()
            ctx.set_source_rgba(1, 0.97, 0.88, lit); ctx.arc(x0, y0, 6, 0, 6.283); ctx.fill()
            text(ctx, lab0, x0, y0 - 28 - 32 * (k_ % 2), 28, hx(GOLD_HEX), lit, align="center")
            cxp, cyp = (x0 + hxp) / 2, min(y0, hyp) - 0.25 * abs(hxp - x0) - 60
            bez = lambda u: ((1 - u) ** 2 * x0 + 2 * (1 - u) * u * cxp + u * u * hxp,
                             (1 - u) ** 2 * y0 + 2 * (1 - u) * u * cyp + u * u * hyp)
            u_p = float(smooth((de - 0.3) / (1.0 - 0.12 * k_)))
            if u_p > 0:
                ctx.set_source_rgba(*hx(GOLD_HEX), 0.55 * fade); ctx.set_line_width(2.0)
                for j in range(int(60 * u_p) + 1):
                    ctx.line_to(*bez(j / 60 * u_p)) if j else ctx.move_to(*bez(0))
                ctx.stroke()
            if 0 < u_p < 1:
                for j in range(8):
                    px, py = bez(max(0.0, u_p - 0.012 * j))
                    sc_ = 0.3 * (1 - j / 8)
                    ctx.save(); ctx.translate(px, py); ctx.scale(sc_, sc_); ctx.translate(-256, -256)
                    ctx.set_source_surface(glow_surface("#ffe7b0"), 0, 0); ctx.paint_with_alpha(0.9 * (1 - j / 8)); ctx.restore()
                px, py = bez(u_p)
                ctx.set_source_rgba(1, 0.98, 0.92, 1.0); ctx.arc(px, py, 5, 0, 6.283); ctx.fill()

    # 7. Warm keepers in the winter dark
    if pw["cold"] > 0.05:
        rng = np.random.default_rng(5)
        for i in range(7):
            x, y = rng.uniform(120, W - 120), rng.uniform(H * 0.25, H * 0.75)
            fl_ = 0.5 + 0.5 * math.sin(t * rng.uniform(0.8, 1.6) + i)
            ctx.save(); ctx.translate(x, y); ctx.scale(0.35, 0.35); ctx.translate(-256, -256)
            ctx.set_source_surface(glow_surface("#f3cf8e"), 0, 0); ctx.paint_with_alpha(pw["cold"] * (0.35 + 0.45 * fl_)); ctx.restore()

    # 8. Bottom time axis (continuous precision vernier ruler + strictly nested smooth labels)
    ax_y = cam["y_base"] + 78
    ruler_a = intro * float(smooth((T - 1943.2) / 0.4))
    if ruler_a > 0.01:
        cream_ax = pal_color("cream", T)
        ctx.set_source_rgba(*cream_ax, 0.28 * ruler_a); ctx.set_line_width(1)
        ctx.move_to(cam["x_left"], ax_y); ctx.line_to(min(W - 20, hxp + 20), ax_y); ctx.stroke()
        ticks, rlabels = ruler_layout(cam)
        ctx.set_line_width(1)
        for x, th_, ta in ticks:
            ctx.set_source_rgba(*cream_ax, ta * ruler_a)
            ctx.move_to(x, ax_y); ctx.line_to(x, ax_y + th_); ctx.stroke()
        for x, lab, la, lsize in rlabels:
            text(ctx, lab, x, ax_y + 36, lsize, cream_ax, la * ruler_a, align="center")

    # 9. Info area (top-left, borderless) + Miss Claude portrait (right side on major problems!)
    claude_presence = 0.0
    for bt in BEATS:
        if not (bt["open"] - 0.2 <= t <= bt["close"] + 0.4) or ov > 0.5:
            continue
        if spec.show_claude and bt.get("claude") and has_claude_pose(bt.get("claude")):
            claude_presence = max(claude_presence, _draw_miss_claude(ctx, bt, t, ov, spec, cd_on))

        a_txt = float(smooth((t - bt["open"] - 0.3) / 0.4)) * (1 - float(smooth((t - bt["close"]) / 0.3)))
        y_end = WIN["desc_y"] + 190
        if a_txt > 0.01:
            y_end = max(y_end, draw_window_text(ctx, bt, a_txt * (1 - ov), T))
        col = tuple(mix(hx("#f2c98a"), pal_color("cream", T), 0.6))
        win = bt.get("win")
        setb = bool(bt.get("setback"))
        if win and win[0] == "viz":
            kind, src, frozen = win[1], win[2], win[3]
            life = max(0.0, t - bt["open"])
            tt_, p_ = (src["lead"] + 0.8, 1.0) if frozen else (life, life / bt["lead"])
            vcol = tuple(mix(np.array(col), hx(COLD_HEX), 0.85)) if setb else col
            # Render viz natively at VS * sc (940x940 in 4K!)
            vpx = int(round(VS * sc))
            vs = cairo.ImageSurface(cairo.FORMAT_ARGB32, vpx, vpx)
            vc = cairo.Context(vs); vc.scale(sc, sc)
            viz_draw(kind, vc, p_, tt_, vcol, refs=frame_refs)
            # Soft bloom computed on half-res alpha for speed + smooth glow
            alpha_v = surf_alpha(vs)
            if sc > 1.0:
                alpha_half = alpha_v[::2, ::2]
                halo_a = np.clip(gaussian_filter(alpha_half, 5.0) * 1.2, 0, 0.6)
                halo = surf_from(np.array(vcol), halo_a, dither=False, refs=frame_refs)
                halo_sc = 2.0 / sc
            else:
                halo = surf_from(np.array(vcol), np.clip(gaussian_filter(alpha_v, 5.0) * 1.2, 0, 0.6), dither=False, refs=frame_refs)
                halo_sc = 1.0 / sc
            k0 = WIN["viz_s"] / VS
            cx0, cy0 = WIN["x"] + WIN["w"] / 2, WIN["viz_y"] + WIN["viz_s"] / 2
            a_win = float(smooth(life / 0.6)) * (1 - float(smooth((t - bt["close"]) / 0.3))) * (1 - ov)
            flies = not frozen and not setb
            fly = float(smooth((t - (bt["at"] - INJECT)) / INJECT)) if flies else 0.0
            dim = (float(smooth(fly / 0.2)) if t <= bt["at"] else 1 - float(smooth((t - bt["at"] - 0.2) / 0.6))) if flies else 0.0
            wa = a_win * (1 - 0.92 * dim) * (0.7 if frozen else 1.0)
            ctx.save(); ctx.translate(cx0 - VS * k0 / 2, cy0 - VS * k0 / 2); ctx.scale(k0, k0)
            ctx.save(); ctx.scale(halo_sc, halo_sc); ctx.set_source_surface(halo, 0, 0); ctx.paint_with_alpha(0.8 * wa); ctx.restore()
            ctx.save(); ctx.scale(1.0 / sc, 1.0 / sc); ctx.set_source_surface(vs, 0, 0); ctx.paint_with_alpha(wa); ctx.restore()
            ctx.restore()
            if flies and fly > 0 and t <= bt["at"]:
                u = fly
                cxp, cyp = mix(cx0, hxp, 0.5), min(cy0, hyp) - 60
                cx_ = (1 - u) ** 2 * cx0 + 2 * (1 - u) * u * cxp + u * u * hxp
                cy_ = (1 - u) ** 2 * cy0 + 2 * (1 - u) * u * cyp + u * u * hyp
                k = k0 * (1 - 0.94 * u)
                va = a_win * (1 - 0.6 * u)
                ctx.save(); ctx.translate(cx_ - VS * k / 2, cy_ - VS * k / 2); ctx.scale(k, k)
                ctx.save(); ctx.scale(halo_sc, halo_sc); ctx.set_source_surface(halo, 0, 0); ctx.paint_with_alpha(0.8 * va); ctx.restore()
                ctx.save(); ctx.scale(1.0 / sc, 1.0 / sc); ctx.set_source_surface(vs, 0, 0); ctx.paint_with_alpha(va); ctx.restore()
                ctx.restore()
        elif win and win[0] == "img":
            ps = photo_surface(win[1], max_w=int(420 * sc), max_h=int(330 * sc), mono=bt["year"] < 2012.7 or setb, cold=setb)
            pw_, ph_ = ps.get_width() / sc, ps.get_height() / sc
            ctx.save(); ctx.translate(WIN["x"] + WIN["w"] / 2 - pw_ / 2, WIN["viz_y"] + WIN["viz_s"] / 2 - ph_ / 2)
            ctx.scale(1.0 / sc, 1.0 / sc); ctx.set_source_surface(ps, 0, 0)
            ctx.paint_with_alpha(a_txt * (1 - ov) * (0.8 if win[3] else 1.0)); ctx.restore()
        elif bt.get("readout"):
            big, small = bt["readout"]
            a = a_txt * (1 - ov)
            gt = glow_text(big, 136, GOLD_HEX, True, sc)
            if gt[1] > 550:
                gt = glow_text(big, int(136 * 530 / gt[1]), GOLD_HEX, True, sc)
            paint_glow_text(ctx, gt, WIN["x"] - 20, WIN["viz_y"] + 30, a)
            text(ctx, small, WIN["x"] + 14, WIN["viz_y"] + 30 + gt[2] - 30, 32, pal_color("cream", T), a)
        if bt.get("cat") and a_txt > 0.01:
            gold = hx(GOLD_HEX)
            bx, by, bw_, bh_ = WIN["x"] + 14, WIN["y"] - 14, measure_advance(ctx, bt["cat"], SERIF, 24, bold=True) + 22, 34
            ctx.set_source_rgba(0.06, 0.05, 0.04, 0.78 * a_txt * (1 - ov)); ctx.rectangle(bx, by, bw_, bh_); ctx.fill()
            ctx.set_source_rgba(*gold, 0.85 * a_txt * (1 - ov)); ctx.set_line_width(1.4); ctx.rectangle(bx, by, bw_, bh_); ctx.stroke()
            text(ctx, bt["cat"], bx + 11, by + 25, 24, gold, a_txt * (1 - ov), bold=True)

    # 10. Active node labels (smooth clamped centering — never flips left/right mid-flight!) & optional side photos
    ov_fade_live = 1.0 - float(smooth(ov / 0.35))
    active_labels: list[tuple[float, float, float]] = []
    max_label_x = 1405.0 if (spec.show_claude and spec.orient == "landscape") else (W - 40.0)
    for bt in BEATS:
        dt = t - bt["at"]
        if has_line and -0.1 < dt < bt["close"] - bt["at"] + 0.8 and ov_fade_live > 0.01:
            a = float(smooth(dt / 0.45)) * (1 - float(smooth((t - (bt["close"] - 0.05)) / 0.65))) * ov_fade_live
            if a > 0.01:
                x, y = float(sx(cam, min(bt["year"], T))), float(line_y(cam, min(bt["year"], T)))
                if bt.get("setback"):
                    text(ctx, bt["label"], x, y + 72, 34, hx(COLD_HEX), a * 0.95, align="center")
                    active_labels.append((x, y + 72, a))
                else:
                    lw = measure_advance(ctx, bt["label"], SERIF, 34, bold=False)
                    # Continuously clamped center below the node — zero sudden alignment teleports
                    cx_l = max(cam["x_left"] + lw * 0.5 + 8.0, min(x, max_label_x - lw * 0.5))
                    text(ctx, bt["label"], cx_l, y + 54, 34, pal_color("cream", T), a, align="center")
                    active_labels.append((cx_l, y + 54, a))
        if has_img(bt.get("image")) and not bt.get("card") and not (spec.show_claude and bt.get("claude")) and -0.1 < dt < PHOTO_SPAN and ov_fade_live > 0.01:
            fade_start = PHOTO_SPAN * 0.77
            fade_dur = PHOTO_SPAN * 0.23
            a = float(smooth(dt / 0.6) * (1 - smooth((dt - fade_start) / fade_dur)))
            if t > bt["close"]:
                a *= 1 - float(smooth((t - bt["close"]) / 0.4))
            pr_, py0_, pmw_, pmh_ = spec.layout["photo"]
            ps = photo_surface(bt["image"], max_w=int(pmw_ * sc), max_h=int(pmh_ * sc), mono=bt["year"] < 2012.7)
            pw_, ph_ = ps.get_width() / sc, ps.get_height() / sc
            ctx.save()
            ctx.translate(W - pr_ - pw_, py0_ + (pmh_ - ph_) / 2 - 4 * dt + (92 if cd_on else 0))
            ctx.scale(1.0 / sc, 1.0 / sc); ctx.set_source_surface(ps, 0, 0)
            ctx.paint_with_alpha(a * ov_fade_live); ctx.restore()

    # 11. Side flashes (smoothly yields to Miss Claude without vertical snapping) & smooth curve KEEP labels
    base_cnt_y = hyp + 76.0
    cnt_y = mix(base_cnt_y, max(base_cnt_y, 705.0), claude_presence) if spec.orient == "landscape" else base_cnt_y
    fl = flash_layout(t, hxp, hyp, cnt_y + 42.0) if has_line and ov_fade_live > 0.01 else []
    fl_x0 = min(hxp + 40.0, W - 380.0)
    fl_top = fl[0][1] - 32.0 if fl else H + 100.0
    fl_vis = max((a for _, _, a, _ in fl), default=0.0)

    if has_line and ov_fade_live > 0.01:
        placed_keep: list[tuple[float, float, float]] = []
        for prio, _idx, ty, name, bt_close in _keep_items():
            if ty > T - 0.02:
                continue
            x, y = float(sx(cam, ty)), float(line_y(cam, ty))
            handoff = (
                float(smooth((t - (bt_close + 0.15)) / 0.85))
                if bt_close is not None
                else float(smooth((T - ty) / 0.25))
            )
            if handoff <= 0.01:
                continue
            edge_l = float(smooth((x - cam["x_left"] - 24.0) / 52.0))
            edge_r = float(smooth((hxp - x - 36.0) / 70.0))
            base_a = handoff * edge_l * edge_r * ov_fade_live
            if base_a <= 0.01:
                continue
            # Smoothly yield to any active beat label near this position
            clr = 1.0
            for ax_, ay_, aa_ in active_labels:
                d = max(abs(x - ax_) / 180.0, abs((y + 34.0) - ay_) / 54.0)
                if d < 1.35:
                    blk = min(1.0, aa_ / 0.35)
                    clr *= 1.0 - blk * (1.0 - float(smooth((d - 0.85) / 0.50)))
            # Smoothly yield to right-side flash column when flashes are active
            if fl_vis > 0.01 and x > fl_x0 - 150.0 and y > fl_top - 60.0:
                dx_fl = float(smooth((fl_x0 - 40.0 - x) / 110.0))
                dy_fl = float(smooth((fl_top - 10.0 - y) / 50.0))
                blk_fl = min(1.0, fl_vis / 0.35)
                clr *= 1.0 - blk_fl * (1.0 - max(dx_fl, dy_fl))
            # Smoothly yield to higher-priority KEEP anchors (fixed order => zero ghost overlap & zero cascades!)
            for px, py, pa in placed_keep:
                d = max(abs(x - px) / 160.0, abs(y - py) / 46.0)
                if d < 1.35:
                    blk = min(1.0, pa / 0.35)
                    clr *= 1.0 - blk * (1.0 - float(smooth((d - 0.85) / 0.50)))
            a = base_a * clr
            if a > 0.025:
                placed_keep.append((x, y, a))
                cold = name.endswith("寒冬")
                text(ctx, name, x + 10, y + 34, 24, hx(COLD_HEX) if cold else pal_color("cream", T), 0.58 * a)

    # 12. Side flashes
    if has_line and ov_fade_live > 0.01:
        for fi, (f, y, a, h_) in enumerate(fl):
            if y > H - 40:
                continue
            a = a * ov_fade_live * ((1.0 - claude_presence) if (fi >= 4 and spec.orient == "landscape") else 1.0)
            if a <= 0.01:
                continue
            x0 = fl_x0
            age = t - f["t"]
            gold = hx(GOLD_HEX)
            text(ctx, f["dl"], x0, y, 22, gold, 0.9 * a, font=LATIN)
            xn = x0 + (62 if len(f["dl"]) <= 5 else 80)
            nc = mix(gold, pal_color("cream", T), float(smooth((age - 0.2) / 0.6)))
            text(ctx, f["name"], xn, y, 27, nc, a, bold=True)
            xt = x0
            if f["tag"]:
                tc = pal_color("cream", T) if f["tag"] in ("新闻", "论文") else gold
                e = text(ctx, f["tag"], x0 + 6, y + 33, 19, tc, a, bold=True)
                ctx.set_source_rgba(*tc, 0.8 * a); ctx.set_line_width(1.4)
                ctx.rectangle(x0, y + 14, e.x_advance + 12, 26); ctx.stroke()
                xt = x0 + e.x_advance + 22
            if f["text"]:
                text(ctx, f["text"], xt, y + 33, 23, pal_color("cream", T), 0.75 * a)
            for k_, (ys_, lab_) in enumerate(FLASH_SRC.get(f["name"], ())):
                ag = age - 0.06 * k_
                if not (0 <= ag < 1.1):
                    continue
                fade = 1 - float(smooth((ag - 0.8) / 0.3))
                x0s, y0s = float(sx(cam, ys_)), float(line_y(cam, ys_))
                x1s, y1s = float(sx(cam, f["year"])), float(line_y(cam, f["year"]))
                cxs, cys = (x0s + x1s) / 2, min(y0s, y1s) - 0.2 * abs(x1s - x0s) - 40
                bz = lambda u: ((1 - u) ** 2 * x0s + 2 * (1 - u) * u * cxs + u * u * x1s,
                                (1 - u) ** 2 * y0s + 2 * (1 - u) * u * cys + u * u * y1s)
                ctx.save(); ctx.translate(x0s, y0s); ctx.scale(0.26, 0.26); ctx.translate(-256, -256)
                ctx.set_source_surface(glow_surface("#ffd978"), 0, 0); ctx.paint_with_alpha(0.85 * fade); ctx.restore()
                text(ctx, lab_, x0s, y0s - 22 - 26 * (k_ % 2), 22, gold, 0.85 * fade, align="center")
                u_ = float(smooth(ag / 0.7))
                ctx.set_source_rgba(*gold, 0.28 * fade); ctx.set_line_width(1.4)
                for j in range(31):
                    ctx.line_to(*bz(j / 30 * u_)) if j else ctx.move_to(*bz(0))
                ctx.stroke()
                if 0 < u_ < 1:
                    px_, py_ = bz(u_)
                    ctx.save(); ctx.translate(px_, py_); ctx.scale(0.18, 0.18); ctx.translate(-256, -256)
                    ctx.set_source_surface(glow_surface("#ffe7b0"), 0, 0); ctx.paint_with_alpha(0.9); ctx.restore()
                    ctx.set_source_rgba(1, 0.98, 0.92, 1.0); ctx.arc(px_, py_, 3.5, 0, 6.283); ctx.fill()
            if age < 0.7:
                px, py = float(sx(cam, f["year"])), float(line_y(cam, f["year"]))
                ctx.set_source_rgba(*(gold if f["tag"] else pal_color("core", T)), 0.9 * (1 - age / 0.7)); ctx.set_line_width(2)
                ctx.arc(px, py, 6 + 44 * float(smooth(age / 0.7)), 0, 6.283); ctx.stroke()

    # 13. Top-right clock & unit indicator
    yr, size = clock_str(T)
    gt_c = glow_text(yr, size, "#efe3c6" if pw["cold"] < 0.5 else "#c9d3df", False, sc)
    cy_ = spec.layout["clock_y"]
    paint_glow_text(ctx, gt_c, W - 40 - gt_c[1] + int(size * 0.5), cy_ - gt_c[3], intro)
    unit = "单位：年" if T < 2023 else ("单位：月" if T < 2026 else "单位：日")
    hint = None
    for ty, msg in ((2023.0, "进入「月」为单位"), (2026.0, "进入「日」为单位")):
        tt0 = float(np.interp(ty, [k[1] for k in KEYS if k[0] < OVERVIEW[0]], [k[0] for k in KEYS if k[0] < OVERVIEW[0]]))
        if 0 <= t - tt0 < 3.6:
            hint = (msg, float(smooth((t - tt0) / 0.4)) * (1 - float(smooth((t - tt0 - 3.0) / 0.6))))
    if hint:
        gt_h = glow_text(hint[0], 40, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt_h, W - 30 - gt_h[1] + 20, cy_ + 50 - gt_h[3] + 10, hint[1] * (1 - ov))
    elif cd_on:
        ca = float(smooth((T - CD_FROM) / 0.15))
        text(ctx, "距离 GPT-3.5 上线", W - 40, cy_ + 48, 26, pal_color("cream", T), 0.8 * ca, align="right")
        gt_d = glow_text(f"还有 {countdown_days(T)} 天", 46, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt_d, W - 40 - gt_d[1] + 23, cy_ + 104 - gt_d[3], ca)
    elif has_line and T > 2022.9:
        text(ctx, unit, W - 40, cy_ + 50, 26, pal_color("cream", T), 0.55 * intro * (1 - ov), align="right")

    # 14. Opening line
    _open_end = 3.4 / PACE_SPEED
    if t < _open_end:
        a = float(smooth(t / (0.3 / PACE_SPEED))) * (1 - float(smooth((t - 2.8 / PACE_SPEED) / (0.5 / PACE_SPEED))))
        gt_o = glow_text("这条线，就是 AI 的 80 年", 56, "#efe3c6", True, sc)
        paint_glow_text(ctx, gt_o, (W - gt_o[1]) / 2, 0.62 * H - gt_o[3], a)

    # 15. The dramatic stop before ChatGPT
    if STOP[0] <= t < STOP[1] + 0.2 / PACE_SPEED:
        k = float(smooth((t - STOP[0]) / (0.6 / PACE_SPEED))) * (1 - float(smooth((t - STOP[1] + 0.1 / PACE_SPEED) / (0.3 / PACE_SPEED))))
        ctx.set_source_rgba(0, 0, 0, 0.6 * k); ctx.paint()
        gt_s = glow_text("时间，开始加速了。", 66, "#efe3c6", True, sc)
        a = float(smooth((t - STOP[0] - 0.5 / PACE_SPEED) / (0.6 / PACE_SPEED))) * (1 - float(smooth((t - STOP[1] + 0.25 / PACE_SPEED) / (0.25 / PACE_SPEED))))
        paint_glow_text(ctx, gt_s, (W - gt_s[1]) / 2, 0.36 * H - gt_s[3], a)
        n_ = countdown_days(T)
        gt_n = glow_text(f"距离 GPT-3.5 上线，还有 {n_} 天" if n_ > 0 else "GPT-3.5 上线", 52, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt_n, (W - gt_n[1]) / 2, 0.36 * H + 120 - gt_n[3], a)

    # 16. The manuscript wall ("借过一下。" — triggered early right at the 722 papers flood after Navier–Stokes!)
    _w_pre = 0.8 / PACE_SPEED
    if WALL[0] - _w_pre <= t < EXCUSE[1] + 0.5 / PACE_SPEED:
        wall_veil = float(smooth((t - (WALL[0] - 0.6 / PACE_SPEED)) / (0.45 / PACE_SPEED))) * (1.0 - float(smooth((t - (EXCUSE[1] - 0.1 / PACE_SPEED)) / (0.45 / PACE_SPEED))))
        if wall_veil > 0.01:
            ctx.set_source_rgba(0.02, 0.018, 0.015, 0.56 * wall_veil); ctx.paint()
    if WALL[0] - _w_pre <= t < EXCUSE[1]:
        fams, famous = math_titles()
        rng = np.random.default_rng(719)
        n_all = len(fams)
        px_, py_ = rng.uniform(-200, W - 80, n_all), rng.uniform(80, H - 260, n_all)
        appear = np.sort(rng.uniform(0, 1, n_all)) ** 0.8
        order = rng.permutation(n_all)
        fill = (t - (WALL[0] - _w_pre)) / (WALL[1] - WALL[0] + _w_pre)
        burst = max(0.0, t - WALL[1]) * PACE_SPEED
        for k in range(n_all):
            if appear[k] > fill:
                break
            num, title = fams[order[k]]
            big = order[k] in famous
            x, y = px_[k], py_[k]
            if burst > 0:
                dx, dy = x - hxp, y - hyp
                dd = math.hypot(dx, dy) + 1e-3
                push = 900 * burst * burst + 380 * burst
                x, y = x + dx / dd * push, y + dy / dd * push
            age = fill - appear[k]
            a = min(1.0, age * 8) * (1 - float(smooth(burst / 0.85)))
            if a <= 0.01:
                continue
            size_m = (38 if big else 22) * (1.6 - 0.6 * min(1.0, age * 6))
            col = hx(GOLD_HEX) if big else pal_color("cream", T)
            text(ctx, f"{num}  {title}" if not big else title, x, y, size_m, col, a * (0.95 if big else 0.6), font=LATIN)
        wall_eqs = (
            "ζ(½ + it) = 0",
            "∂u/∂t + (u·∇)u = −∇p + νΔu + f",
            "rank E(ℚ) = ord L(E, 1)",
            "3-SAT ∈ DTIME(2^{o(n)})",
            "VP ≠ VNP",
            "F_μν = ∂_μ A_ν − ∂_ν A_μ",
        )
        for j, eq in enumerate(wall_eqs):
            a = float(smooth((fill - 0.15 - 0.11 * j) * 5)) * (1 - float(smooth(burst / 0.85)))
            if a > 0.01:
                set_font(ctx, MATH_FONT, bold=False, size=52 if j in (0, 2) else 44)
                ex, ey = (80 + (j * 331) % int(0.68 * W), int(0.2 * H) + (j * 523) % int(0.52 * H))
                if burst > 0:
                    dx, dy = ex - hxp, ey - hyp
                    dd = math.hypot(dx, dy) + 1e-3
                    push = 900 * burst * burst + 380 * burst
                    ex, ey = ex + dx / dd * push, ey + dy / dd * push
                ctx.set_source_rgba(*hx("#f6d99c"), 0.88 * a); ctx.move_to(ex, ey); ctx.show_text(eq)
        if burst > 0:
            ctx.save(); ctx.translate(hxp, hyp); bsc = 1.2 + 4 * min(1.0, burst); ctx.scale(bsc, bsc); ctx.translate(-256, -256)
            ctx.set_source_surface(glow_surface("#ffe7b0"), 0, 0); ctx.paint_with_alpha(max(0.0, 1 - burst / 2.5)); ctx.restore()

    if EXCUSE[0] <= t < EXCUSE[1] + 0.5 / PACE_SPEED:
        a = float(smooth((t - EXCUSE[0] - 0.08 / PACE_SPEED) / (0.35 / PACE_SPEED))) * (1 - float(smooth((t - EXCUSE[1] + 0.05 / PACE_SPEED) / (0.45 / PACE_SPEED))))
        gt_e = glow_text("借过一下。", 124, "#fff4d8", True, sc)
        paint_glow_text(ctx, gt_e, (W - gt_e[1]) / 2, 0.5 * H - gt_e[3] + 40, a)

    # 17. Final Overview & Closing Compression Lines (pre-solved layout => zero jumping during zoom-out!)
    if ov > 0.01 and has_line:
        plan = _overview_landmark_layout(spec.orient)
        for k, ((ty, dl, name), (kind, dy, wn, _wd)) in enumerate(zip(LANDMARKS, plan)):
            a = float(smooth((t - OVERVIEW[0] - (1.0 + 0.14 * k) / PACE_SPEED) / (0.45 / PACE_SPEED)))
            if a <= 0.005:
                continue
            x, y = float(sx(cam, ty)), float(line_y(cam, ty))
            ly = y + dy
            ctx.set_source_rgba(1, 0.97, 0.9, a); ctx.arc(x, y, 5, 0, 6.283); ctx.fill()
            ctx.set_source_rgba(*pal_color("cream", T), 0.4 * a); ctx.set_line_width(1)
            if kind == "up":
                ctx.move_to(x, y - 6); ctx.line_to(x, ly + 8); ctx.stroke()
                text(ctx, dl, x, ly - 26, 21, hx(GOLD_HEX), a, align="center")
                text(ctx, name, x, ly + 2, 25, pal_color("cream", T), a, align="center")
            elif kind == "right":
                ctx.move_to(x + 6, y); ctx.line_to(x + 26, ly - 8); ctx.stroke()
                text(ctx, dl, x + 30, ly, 20, hx(GOLD_HEX), a, align="left")
                text(ctx, name, x + 30 + _wd + 10, ly, 24, pal_color("cream", T), a, align="left")
            else:
                ctx.move_to(x - 6, y); ctx.line_to(x - 28, ly - 8); ctx.stroke()
                text(ctx, name, x - 32, ly, 24, pal_color("cream", T), a, align="right")
                text(ctx, dl, x - 32 - wn - 10, ly, 20, hx(GOLD_HEX), a, align="right")

    if ov > 0.5 and has_line and t >= OVERVIEW[1]:
        a1 = float(smooth((t - OVERVIEW[1]) / 0.4))
        a2 = float(smooth((t - (OVERVIEW[1] + PACING_UNIT)) / 0.4))
        yb = ax_y + 84
        x0b, xkb, xtb = float(sx(cam, 1943.95)), float(sx(cam, 2022.915)), float(sx(cam, STORY_END))
        cream, gold = pal_color("cream", T), hx(GOLD_HEX)

        def brace(xa, xb, col, a_):
            ctx.set_source_rgba(*col, a_); ctx.set_line_width(2)
            ctx.move_to(xa, yb - 12); ctx.line_to(xa, yb); ctx.line_to(xb, yb); ctx.line_to(xb, yb - 12); ctx.stroke()

        brace(x0b, xkb - 6, cream, 0.7 * a1)
        text(ctx, "1943 → GPT-3.5：79 年", (x0b + xkb) / 2, yb + 46, 32, cream, 0.9 * a1, align="center")
        if a2 > 0:
            ts_ = np.linspace(2022.915, STORY_END, 160)
            xs_, ys_ = sx(cam, ts_), line_y(cam, ts_)
            ctx.set_source_rgba(*gold, 0.9 * a2); ctx.set_line_width(7)
            ctx.move_to(float(xs_[0]), float(ys_[0]))
            for x_, y_ in zip(xs_[1:], ys_[1:]):
                ctx.line_to(float(x_), float(y_))
            ctx.stroke()
            brace(xkb, xtb, gold, a2)
            gt_days = glow_text(f"GPT-3.5 → 至今：{DAYS_SINCE_GPT35} 天", 48, GOLD_HEX, True, sc)
            paint_glow_text(ctx, gt_days, min(xtb + 27, W - 20) - gt_days[1], yb + 128 - gt_days[3], a2)

    if t >= CLOSING_T0 and not hide_closing:
        cx0, cy0, cdy = spec.layout["closing"]
        for k, (lhs, rhs) in enumerate(CLOSING):
            a = float(smooth((t - CLOSING_TS[k]) / (0.35 / PACE_SPEED)))
            if a <= 0:
                continue
            y = cy0 + cdy * k
            # Float directly on the starry cosmos (zero black backdrop box/curtain!) with crisp text drop-shadow
            text(ctx, lhs + "：", cx0 + 2.0, y + 2.0, 31, np.array([0.0, 0.0, 0.0]), 0.65 * a)
            e = text(ctx, lhs + "：", cx0, y, 31, pal_color("cream", T), a)
            gt_r = glow_text(rhs, 40, GOLD_HEX, True, sc)
            paint_glow_text(ctx, gt_r, cx0 + e.x_advance - 18, y - gt_r[3] + 6, a)
        if t >= QUESTION_T:
            a = float(smooth((t - QUESTION_T) / (0.6 / PACE_SPEED)))
            gt_q = glow_text("下一次，还要多久？", 56, "#fff4d8", True, sc)
            paint_glow_text(ctx, gt_q, cx0 - 28, cy0 + cdy * len(CLOSING) + 52 - gt_q[3], a)

    # 16b. Center-stage animated AI breakthrough cutscenes (ChatGPT / DeepSeek / Gemini / Claude!)
    if not hide_closing:
        for cs in CUTSCENES:
            if cs["t0"] <= t <= cs["t1"]:
                draw_cutscene(ctx, t, cs, spec)
                break

    if t >= FADE[0]:
        ctx.set_source_rgba(0, 0, 0, float(smooth((t - FADE[0]) / (FADE[1] - FADE[0])))); ctx.paint()

    s.flush()
    frame_refs.clear()
    return s


def render_frame(t: float, spec: RenderSpec) -> cairo.ImageSurface:
    s_ = _render_frame(t, spec)
    shake = 0.0
    for bt in BEATS:
        if bt.get("major") and 0 <= t - bt["at"] < 0.45:
            shake = max(shake, (3 + 6 * min(1.0, bt["major"] / 150)) * (1 - (t - bt["at"]) / 0.45))
    # Subtle kinetic camera shake when DeepSeek shatters the $60 compute barrier
    for cs in CUTSCENES:
        if cs["kind"] == "deepseek_r1" and cs["t0"] <= t <= cs["t1"]:
            hit_t = cs["t0"] + 0.46 * (cs["t1"] - cs["t0"])
            if 0 <= t - hit_t < 0.35:
                shake = max(shake, 8.0 * (1.0 - (t - hit_t) / 0.35))
    if shake <= 0:
        return s_
    out = cairo.ImageSurface(cairo.FORMAT_ARGB32, spec.w, spec.h)
    c = cairo.Context(out)
    c.set_source_rgb(0, 0, 0); c.paint()
    c.set_source_surface(s_, shake * spec.scale * math.sin(t * 91), shake * spec.scale * math.cos(t * 77))
    c.paint()
    out.flush()
    return out


def frame_bytes(t: float, spec: RenderSpec) -> bytes:
    s = render_frame(t, spec)
    return bytes(s.get_data())


def render_cover(out_path, spec: RenderSpec) -> None:
    """Render a native 4K cover directly from the overview frame + title (and optional character sprite)."""
    from PIL import Image

    # Take the clean overview frame with all landmarks fully visible, closing text hidden
    t_cov = OVERVIEW[1] + 3.2 / PACE_SPEED
    s = _render_frame(t_cov, spec, hide_closing=True)
    ctx = cairo.Context(s)
    sc = spec.scale
    W, H = spec.logical_w, spec.logical_h
    ctx.scale(sc, sc)

    # Authentic Terracotta-Orange Miss Claude (CC BY-NC-SA 4.0) standing cleanly above 1958 landmark
    has_char = False
    if spec.show_claude and spec.orient == "landscape":
        csurf = load_character_sprite("claude_riemann.png", int(260 * sc), int(392 * sc))
        if csurf is not None:
            has_char = True
            pw, ph = csurf.get_width() / sc, csurf.get_height() / sc
            ctx.save()
            ctx.translate(82 + pw * 0.5, 18 + ph * 0.5)
            ctx.scale(0.76, 0.92)
            ctx.translate(-256, -256)
            ctx.set_source_surface(glow_surface("#e88a68"), 0, 0)
            ctx.paint_with_alpha(0.28)
            ctx.restore()
            ctx.save()
            ctx.translate(82, 18)
            ctx.scale(1.0 / sc, 1.0 / sc)
            ctx.set_source_surface(csurf, 0, 0)
            ctx.get_source().set_filter(cairo.FILTER_GOOD)
            ctx.paint_with_alpha(0.96)
            ctx.restore()

    # Main cover title
    if spec.orient == "landscape":
        tx = 355 if has_char else 110
        gt1 = glow_text("AI 发展史", 112, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt1, tx, 175 - gt1[3], 1.0)
        gt2 = glow_text(f"79 年 vs {DAYS_SINCE_GPT35} 天 · 时间正在加速", 44, "#efe3c6", True, sc)
        paint_glow_text(ctx, gt2, tx + 10, 265 - gt2[3], 0.95)
        text(ctx, f"{STORY_START_YEAR} — {STORY_END_DATE.year} · 从人工神经元到生命、具身与千禧前沿", tx + 28, 325, 30, hx("#dcd2be"), 0.85)
    else:
        gt1 = glow_text("AI 发展史", 104, GOLD_HEX, True, sc)
        paint_glow_text(ctx, gt1, (W - gt1[1]) / 2, 270 - gt1[3], 1.0)
        gt2 = glow_text(f"79 年 vs {DAYS_SINCE_GPT35} 天", 48, "#efe3c6", True, sc)
        paint_glow_text(ctx, gt2, (W - gt2[1]) / 2, 360 - gt2[3], 0.95)

    s.flush()
    buf = np.ndarray((spec.h, s.get_stride() // 4, 4), np.uint8, s.get_data())[:, : spec.w, :3]
    im = Image.fromarray(buf[..., ::-1], mode="RGB")
    im.save(out_path, quality=95)
