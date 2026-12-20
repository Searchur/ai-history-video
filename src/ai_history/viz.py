"""Algorithm & mathematical breakthrough visualizations rendered in the info window (native 4K vector)."""

from __future__ import annotations

import math

import cairo
import numpy as np

from .config import LATIN, MATH_FONT, SERIF, hx, mix, smooth
from .fonts import set_font
from .graphics import diffusion_arrays, surf_from

VS = 470  # Logical drawing canvas size; rendered at VS * scale (940x940 in 4K)

BARS = {
    "gpt4": dict(unit="模拟律师考试：超过多少考生", vmax=100, items=[("GPT-3.5", 10, "约 10%"), ("GPT-4", 90, "约 90%")]),
    "o1": dict(unit="AIME 2024 数学竞赛正确率", vmax=100, items=[("GPT-4o", 12, "12%"), ("o1", 74, "74%")]),
    "r1": dict(unit="每百万输出 token 的价格", vmax=60, items=[("o1", 60, "$60"), ("R1", 2.19, "$2.19")]),
    "turing": dict(unit="三方对话测试：被当成真人的比例", vmax=100, ref=(50, "随机猜 50%"),
                   items=[("ELIZA", 23, "23%"), ("GPT-4.5", 73, "73%")]),
    "imo": dict(unit="国际数学奥赛得分（满分 42）", vmax=42, ref=(35, "2025 金牌线"),
                items=[("2024 银牌", 28, "28"), ("2025 金牌", 35, "35")]),
    "icpc": dict(unit="ICPC 2025 世界总决赛（共 12 题）", vmax=12,
                 items=[("Gemini", 10, "10"), ("人类最佳", 11, "11"), ("OpenAI", 12, "12")]),
    "gpt54": dict(unit="OSWorld 电脑操作测试", vmax=100, ref=(72.4, "人类 72.4%"),
                  items=[("GPT-5.2", 47.3, "47.3%"), ("GPT-5.4", 75.0, "75.0%")]),
}


def viz_draw(kind: str, ctx: cairo.Context, p: float, tt: float, col, refs: list | None = None) -> None:
    """Draw algorithm or math breakthrough `kind` in logical VS x VS coordinates."""
    r, g, b = col
    S = VS

    def dot(x, y, rad, a=1.0, c=col):
        ctx.set_source_rgba(*c, a)
        ctx.arc(x, y, rad, 0, 2 * math.pi)
        ctx.fill()

    def line(x0, y0, x1, y1, wdt, a, c=col):
        ctx.set_source_rgba(*c, a)
        ctx.set_line_width(wdt)
        ctx.move_to(x0, y0)
        ctx.line_to(x1, y1)
        ctx.stroke()

    if kind in ("neuron", "perceptron"):
        ins = [(S * 0.16, S * (0.22 + 0.19 * i)) for i in range(4)]
        n = (S * 0.58, S * 0.5)
        ws = [0.9, 0.35, 0.7, 0.5] if kind == "perceptron" else [0.6] * 4
        if kind == "perceptron":
            k = smooth((tt - 1.0) / 3.5)
            ws = [mix(0.4, w, k) for w in ws]
        for (x, y), w in zip(ins, ws):
            line(x, y, *n, 1.2 + 5 * w, 0.35)
            for j in range(2):
                f = (tt * 0.8 + j * 0.5 + y / S) % 1.0
                dot(mix(x, n[0], f), mix(y, n[1], f), 3.5, 0.9 * w + 0.1)
            dot(x, y, 9, 0.9)
        fire = 0.5 + 0.5 * math.sin(tt * 3.2)
        dot(*n, 26, 0.25 + 0.5 * fire)
        dot(*n, 14, 1.0)
        line(n[0] + 26, n[1], S * 0.9, n[1], 2.5, 0.5 + 0.4 * fire)
        ctx.set_source_rgba(r, g, b, 0.6); ctx.set_line_width(2)
        bx, by = S * 0.72, S * 0.78
        ctx.move_to(bx, by); ctx.line_to(bx + 40, by); ctx.line_to(bx + 40, by - 40); ctx.line_to(bx + 80, by - 40); ctx.stroke()

    elif kind == "turing":
        line(S * 0.5, S * 0.12, S * 0.5, S * 0.88, 2.0, 0.6)
        dot(S * 0.25, S * 0.32, 22, 0.85)
        ctx.set_source_rgba(r, g, b, 0.85); ctx.set_line_width(3)
        ctx.arc(S * 0.25, S * 0.62, 42, math.pi * 1.05, math.pi * 1.95); ctx.stroke()
        ctx.rectangle(S * 0.66, S * 0.26, 70, 70); ctx.stroke()
        ctx.rectangle(S * 0.69, S * 0.29, 52, 34); ctx.stroke()
        for j in range(3):
            f = (tt * 0.45 + j / 3) % 1.0
            x = mix(S * 0.3, S * 0.72, f if j % 2 == 0 else 1 - f)
            dot(x, S * (0.46 + 0.06 * j), 5, 0.9)
        dot(S * 0.5, S * 0.18 + 6 * math.sin(tt * 2), 7, 1.0)

    elif kind == "tree":
        root = (S * 0.5, S * 0.14)
        k = smooth(tt / 4.0)
        lev = [[root]]
        for d in range(1, 4):
            cur = []
            for x, y in lev[-1]:
                for j in (-1, 1):
                    cur.append((x + j * S * 0.42 / (2**d), y + S * 0.24))
            lev.append(cur)
        for d in range(1, 4):
            vis = smooth(k * 3 - (d - 1))
            for i, (x, y) in enumerate(lev[d]):
                px, py = lev[d - 1][i // 2]
                line(px, py, mix(px, x, vis), mix(py, y, vis), 2, 0.55)
                if vis > 0.95:
                    dot(x, y, 7 if d < 3 else 5, 0.9)
        dot(*root, 10, 1.0)
        best = int(tt * 1.5) % 8
        x, y, idx = root[0], root[1], 0
        for d in range(1, 4):
            idx = idx * 2 + ((best >> (3 - d)) & 1)
            nx, ny = lev[d][idx]
            line(x, y, nx, ny, 4, 0.9 * k)
            x, y = nx, ny

    elif kind == "chat":
        for i in range(4):
            vis = smooth(tt * 1.1 - i * 0.9)
            left = i % 2 == 0
            w = S * (0.55 if left else 0.45) * vis
            x = S * 0.1 if left else S * 0.9 - w
            y = S * (0.15 + 0.2 * i)
            ctx.set_source_rgba(r, g, b, 0.18 if left else 0.4)
            ctx.rectangle(x, y, w, S * 0.11); ctx.fill()
            for k in range(3):
                ctx.set_source_rgba(r, g, b, 0.75)
                ctx.rectangle(x + 12, y + 12 + k * 14, max(0.0, w - 24) * (0.9 - 0.25 * k), 5); ctx.fill()

    elif kind == "rules":
        cols = [S * 0.18, S * 0.5, S * 0.82]
        boxes = [[(cols[0], S * (0.2 + 0.2 * i)) for i in range(4)],
                 [(cols[1], S * (0.3 + 0.2 * i)) for i in range(3)],
                 [(cols[2], S * 0.5)]]
        fire = int(tt * 2) % 4
        for a_, b_ in ((0, 1), (1, 2)):
            for i, (x0, y0) in enumerate(boxes[a_]):
                for j, (x1, y1) in enumerate(boxes[b_]):
                    if (i + j) % 2 == 0 or b_ == 2:
                        line(x0 + 28, y0, x1 - 28, y1, 1.5, 0.35 if i != fire else 0.95)
        for c_, bs in enumerate(boxes):
            for i, (x, y) in enumerate(bs):
                ctx.set_source_rgba(r, g, b, 0.95 if (c_ == 0 and i == fire) or c_ == 2 else 0.5)
                ctx.set_line_width(2); ctx.rectangle(x - 28, y - 18, 56, 36); ctx.stroke()

    elif kind == "selfplay":
        for i, (x, y) in enumerate([(S * 0.25, S * 0.4), (S * 0.75, S * 0.4)]):
            dot(x, y, 24, 0.85 if (int(tt * 2) % 2) == i else 0.35)
        for j in range(4):
            f = (tt * 0.9 + j / 4) % 1.0
            dot(mix(S * 0.3, S * 0.7, f if j % 2 == 0 else 1 - f), S * 0.4 + 20 * math.sin(f * math.pi), 4, 0.9)
        v = 0.5 + 0.35 * (1 - math.exp(-tt / 1.8)) * math.sin(tt * 1.3) ** 2
        ctx.set_source_rgba(r, g, b, 0.3); ctx.rectangle(S * 0.15, S * 0.72, S * 0.7, 14); ctx.fill()
        ctx.set_source_rgba(r, g, b, 0.95); ctx.rectangle(S * 0.15, S * 0.72, S * 0.7 * v, 14); ctx.fill()

    elif kind == "lstm":
        cx_, cy_ = S * 0.5, S * 0.48
        ctx.set_source_rgba(r, g, b, 0.5); ctx.set_line_width(3); ctx.arc(cx_, cy_, S * 0.22, 0, 6.283); ctx.stroke()
        for j in range(5):
            a_ = tt * 1.6 + j * 1.2566
            dot(cx_ + S * 0.22 * math.cos(a_), cy_ + S * 0.22 * math.sin(a_), 5 if j else 9, 0.9)
        for k_, x in enumerate((S * 0.12, S * 0.88)):
            gate = 0.5 + 0.5 * math.sin(tt * 2.2 + k_ * 2)
            line(x, cy_, cx_ + (-1 if k_ == 0 else 1) * S * 0.22, cy_, 2 + 4 * gate, 0.3 + 0.6 * gate)
        dot(cx_, cy_, 16, 0.9)

    elif kind == "conv":
        n = 8
        cell = S * 0.06
        ox, oy = S * 0.08, S * 0.22
        pos = int(tt * 4) % ((n - 2) * (n - 2))
        kx, ky = pos % (n - 2), pos // (n - 2)
        for i in range(n):
            for j in range(n):
                v = 0.25 + 0.6 * ((i * 3 + j * 5) % 7 == 0 or (i - 4) ** 2 + (j - 3) ** 2 < 5)
                ctx.set_source_rgba(r, g, b, 0.15 + 0.55 * v)
                ctx.rectangle(ox + i * cell, oy + j * cell, cell - 3, cell - 3); ctx.fill()
        ctx.set_source_rgba(r, g, b, 1.0); ctx.set_line_width(3)
        ctx.rectangle(ox + kx * cell - 2, oy + ky * cell - 2, 3 * cell + 1, 3 * cell + 1); ctx.stroke()
        fx, fy, fc = S * 0.62, S * 0.3, S * 0.05
        for q_ in range(pos + 1):
            i, j = q_ % (n - 2), q_ // (n - 2)
            ctx.set_source_rgba(r, g, b, 0.85); ctx.rectangle(fx + i * fc, fy + j * fc, fc - 3, fc - 3); ctx.fill()
        line(ox + (kx + 3) * cell, oy + (ky + 1.5) * cell, fx + kx * fc, fy + ky * fc, 1.5, 0.6)

    elif kind == "layers":
        nl = 1 + min(5, int(tt * 1.2))
        for l in range(nl):
            x = S * (0.14 + 0.15 * l)
            for i in range(5 - (l % 2)):
                y = S * (0.24 + 0.13 * i + 0.065 * (l % 2))
                dot(x, y, 8, 0.9)
                if l < nl - 1:
                    for j in range(5 - ((l + 1) % 2)):
                        line(x, y, x + S * 0.15, S * (0.24 + 0.13 * j + 0.065 * ((l + 1) % 2)), 1, 0.2)

    elif kind == "mosaic":
        n, cell = 7, S * 0.115
        filled = int(tt * 14)
        tones = np.random.default_rng(9).uniform(0.25, 0.9, n * n)
        for q_ in range(min(filled, n * n)):
            i, j = q_ % n, q_ // n
            ctx.set_source_rgba(r, g, b, 0.18 + 0.5 * tones[q_])
            ctx.rectangle(S * 0.06 + i * cell, S * 0.08 + j * cell, cell - 5, cell - 5); ctx.fill()
        if filled > n * n:
            for q_ in (3, 17, 30, 44):
                i, j = q_ % n, q_ // n
                ctx.set_source_rgba(r, g, b, 1.0); ctx.set_line_width(3)
                ctx.rectangle(S * 0.06 + i * cell - 3, S * 0.08 + j * cell - 3, cell + 1, cell + 1); ctx.stroke()

    elif kind == "cnn":
        for l in range(5):
            sz = S * (0.42 - 0.07 * l)
            x, y = S * (0.08 + 0.17 * l), S * 0.5 - sz / 2
            for d in range(3):
                ctx.set_source_rgba(r, g, b, 0.18 + 0.12 * d); ctx.rectangle(x + d * 8, y + d * 8, sz * 0.5, sz); ctx.fill()
            f = (tt * 1.2 - l * 0.35) % 2.0
            if f < 1:
                dot(x + sz * 0.25 + 8, y + sz * f, 5, 0.95)
        dot(S * 0.92, S * 0.5, 14, 0.5 + 0.5 * math.sin(tt * 3))

    elif kind == "mcts":
        root = (S * 0.5, S * 0.12)
        kids = [(S * (0.14 + 0.144 * i), S * 0.42) for i in range(6)]
        visits = [3, 2, 4, 9, 3, 2]
        grow = 1 + tt * 2.2
        for i, (x, y) in enumerate(kids):
            v = visits[i] * (1 + (grow if i == 3 else grow * 0.15))
            line(*root, x, y, 1 + min(9, v * 0.25), 0.35 + (0.55 if i == 3 else 0))
            dot(x, y, 7, 0.9)
        best = kids[3]
        for j in range(4):
            gx, gy = best[0] + (j - 1.5) * S * 0.09, S * 0.7
            line(*best, gx, gy, 2 + (3 if j == 1 else 0), 0.5)
            dot(gx, gy, 5, 0.85)
        dot(*root, 11, 1.0)
        f = (tt * 0.9) % 1.0
        dot(mix(root[0], best[0], f), mix(root[1], best[1], f), 5, 1.0)

    elif kind == "attention":
        n = 7
        xs_ = [S * (0.1 + 0.8 * i / (n - 1)) for i in range(n)]
        q = int(tt * 1.5) % n
        for j in range(n):
            if j == q:
                continue
            w = 0.15 + 0.85 * (1 if j == (q + 3) % n else 0.25 * ((q * 7 + j * 3) % 4) / 3)
            ctx.set_source_rgba(r, g, b, 0.15 + 0.75 * w); ctx.set_line_width(1 + 5 * w)
            x0, x1 = xs_[q], xs_[j]
            ctx.move_to(x0, S * 0.62)
            ctx.curve_to(x0, S * 0.62 - abs(x1 - x0) * 0.6, x1, S * 0.62 - abs(x1 - x0) * 0.6, x1, S * 0.62)
            ctx.stroke()
        for i, x in enumerate(xs_):
            dot(x, S * 0.62, 11 if i == q else 8, 1.0 if i == q else 0.7)
            ctx.set_source_rgba(r, g, b, 0.35); ctx.rectangle(x - 16, S * 0.7, 32, 8); ctx.fill()

    elif kind == "protein":
        n, k = 26, smooth(tt / 4.0)
        pts = []
        for i in range(n):
            a0 = (S * (0.08 + 0.84 * i / (n - 1)), S * 0.5 + 18 * math.sin(i * 1.3))
            ang, rad = i * 0.55, S * (0.08 + 0.25 * (i / n))
            a1 = (S * 0.5 + rad * math.cos(ang), S * 0.5 + rad * math.sin(ang) * 0.8)
            pts.append((mix(a0[0], a1[0], k), mix(a0[1], a1[1], k)))
        ctx.set_source_rgba(r, g, b, 0.6); ctx.set_line_width(3)
        ctx.move_to(*pts[0])
        for pt in pts[1:]:
            ctx.line_to(*pt)
        ctx.stroke()
        for i, pt in enumerate(pts):
            dot(*pt, 6 if i % 3 else 9, 0.9)

    elif kind == "diffusion":
        img, noise = diffusion_arrays()
        steps = 50
        k = min(steps, int(steps * smooth(tt / 3.6)))
        ab = (k / steps) ** 1.7
        x = np.clip(math.sqrt(ab) * img + math.sqrt(1 - ab) * noise * 0.9 + 0.5 * (1 - math.sqrt(ab)) * 0.3, 0, 1)
        sz = int(S * 0.78)
        A8 = np.clip(x, 0, 1)
        surf = surf_from(np.dstack([A8 * r, A8 * g, A8 * b]), np.ones_like(A8), dither=False, refs=refs)
        ctx.save(); ctx.translate(S * 0.11, S * 0.04); ctx.scale(sz / A8.shape[1], sz / A8.shape[0])
        ctx.set_source_surface(surf, 0, 0)
        ctx.get_source().set_filter(cairo.FILTER_NEAREST if k < steps * 0.4 else cairo.FILTER_BILINEAR)
        ctx.paint(); ctx.restore()
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(26)
        ctx.set_source_rgba(r, g, b, 0.9); ctx.move_to(S * 0.11, S * 0.9); ctx.show_text(f"去噪 第 {k} / {steps} 步")

    elif kind == "unitdist":
        k = smooth((tt - 1.5) / 2.5)
        n, pts = 5, []
        for i in range(n):
            for j in range(n):
                gx, gy = S * (0.2 + 0.15 * i), S * (0.2 + 0.15 * j)
                ang = i * 2.4 + j * 1.1
                nx = S * 0.5 + S * 0.32 * math.cos(ang) * (0.35 + 0.65 * ((i + j) % 3) / 2)
                ny = S * 0.5 + S * 0.32 * math.sin(ang) * (0.35 + 0.65 * ((i * j) % 3) / 2)
                pts.append((mix(gx, nx, k), mix(gy, ny, k)))
        for i, (x0, y0) in enumerate(pts):
            for j in range(i + 1, len(pts)):
                x1, y1 = pts[j]
                if abs(math.hypot(x1 - x0, y1 - y0) - S * 0.15) < S * (0.012 + 0.03 * k):
                    line(x0, y0, x1, y1, 1.6, 0.7)
        for x, y in pts:
            dot(x, y, 5, 0.95)

    elif kind == "ns":
        for j in range(9):
            ctx.set_source_rgba(r, g, b, 0.35); ctx.set_line_width(1.6)
            y0 = S * (0.52 + 0.05 * j)
            ctx.move_to(S * 0.04, y0)
            for i in range(1, 40):
                x = S * (0.04 + 0.024 * i)
                ctx.line_to(x, y0 + 14 * math.sin(i * 0.35 + tt * 2.0 + j * 0.7) * (1 + 0.15 * j))
            ctx.stroke()
        set_font(ctx, MATH_FONT, bold=False)
        ctx.set_source_rgba(r, g, b, min(1.0, tt / 1.2))
        ctx.set_font_size(28); ctx.move_to(S * 0.04, S * 0.2); ctx.show_text("∂u/∂t + (u·∇)u = −∇p + νΔu + f")
        ctx.set_font_size(28); ctx.move_to(S * 0.04, S * 0.32); ctx.show_text("∇·u = 0")

    elif kind == "eth":
        # Refutation of the Exponential Time Hypothesis (ETH): 3-SAT breaks beneath 2^{εn} barrier
        line(S * 0.12, S * 0.80, S * 0.94, S * 0.80, 1.6, 0.6)
        line(S * 0.12, S * 0.80, S * 0.12, S * 0.16, 1.6, 0.6)
        set_font(ctx, SERIF, bold=True)
        ctx.set_source_rgba(r, g, b, 0.85); ctx.set_font_size(24)
        ctx.move_to(S * 0.14, S * 0.13); ctx.show_text("3-SAT  时间复杂度")
        # Old ETH lower bound barrier (dashed red-gold)
        ctx.set_source_rgba(0.92, 0.42, 0.30, 0.75); ctx.set_line_width(2.4); ctx.set_dash([8, 6])
        for j in range(41):
            u = j / 40.0
            x = S * (0.14 + 0.76 * u)
            y = S * (0.78 - 0.56 * (u**1.7))
            ctx.line_to(x, y) if j else ctx.move_to(x, y)
        ctx.stroke(); ctx.set_dash([])
        set_font(ctx, SERIF, bold=False)
        ctx.set_font_size(21); ctx.move_to(S * 0.54, S * 0.28); ctx.show_text("ETH 下界 2^(εn)")
        # New sub-exponential algorithm curve piercing beneath the wall
        prog = float(smooth(tt / 2.2))
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.98); ctx.set_line_width(4.0)
        steps = max(2, int(45 * prog))
        for j in range(steps):
            u = j / 44.0
            x = S * (0.14 + 0.76 * u)
            y = S * (0.78 - 0.28 * (u**0.92))
            ctx.line_to(x, y) if j else ctx.move_to(x, y)
        ctx.stroke()
        if prog > 0.15:
            u = (steps - 1) / 44.0
            dot(S * (0.14 + 0.76 * u), S * (0.78 - 0.28 * (u**0.92)), 7, 1.0, (1.0, 0.92, 0.65))
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(26)
        ctx.set_source_rgba(1.0, 0.86, 0.48, float(smooth((tt - 1.2) / 0.6)))
        ctx.move_to(S * 0.36, S * 0.63); ctx.show_text("击穿 27 年假设 · Lean 4 ✓")

    elif kind == "yangmills":
        # 4D pure Yang–Mills existence: animated gauge lattice & Wilson loops + F_{μν}
        set_font(ctx, MATH_FONT, bold=False)
        ctx.set_source_rgba(r, g, b, min(1.0, tt / 0.8)); ctx.set_font_size(24)
        ctx.move_to(S * 0.04, S * 0.14); ctx.show_text("F_μν = ∂_μ A_ν − ∂_ν A_μ + [A_μ, A_ν]")
        # 4D lattice projection
        ox, oy, cell = S * 0.14, S * 0.24, S * 0.14
        for i in range(5):
            for j in range(3):
                x, y = ox + i * cell + j * 14, oy + j * cell * 0.82
                if i < 4:
                    line(x, y, x + cell, y, 1.8, 0.45)
                if j < 2:
                    line(x, y, x + 14, y + cell * 0.82, 1.8, 0.45)
                dot(x, y, 4.5, 0.85)
        # Highlighted Wilson loop circulating around a plaquette
        lp = (tt * 1.4) % 4.0
        idx_p = int(tt * 0.7) % 6
        pi, pj = idx_p % 3, idx_p // 3
        p0 = (ox + (pi + 1) * cell + pj * 14, oy + pj * cell * 0.82)
        p1 = (p0[0] + cell, p0[1])
        p2 = (p1[0] + 14, p1[1] + cell * 0.82)
        p3 = (p0[0] + 14, p0[1] + cell * 0.82)
        loop = [p0, p1, p2, p3, p0]
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.95); ctx.set_line_width(3.5)
        ctx.move_to(*loop[0])
        for pt in loop[1:]:
            ctx.line_to(*pt)
        ctx.stroke()
        seg = int(lp)
        frac = lp - seg
        dot(mix(loop[seg][0], loop[seg + 1][0], frac), mix(loop[seg][1], loop[seg + 1][1], frac), 7, 1.0, (1.0, 0.96, 0.82))
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(24)
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.95); ctx.move_to(S * 0.08, S * 0.82); ctx.show_text("四维存在性：Lean 核验 ✓")
        ctx.set_source_rgba(r, g, b, 0.65); ctx.move_to(S * 0.08, S * 0.91); ctx.show_text("质量间隙（Mass Gap）：尚未解决")

    elif kind == "riemann":
        # The Riemann Hypothesis: critical strip 0 < Re(s) < 1, glowing critical line Re(s)=1/2, non-trivial zeros
        x0, x1, y0, y1 = S * 0.16, S * 0.84, S * 0.18, S * 0.78
        xc = (x0 + x1) / 2  # Re(s) = 1/2
        # Critical strip shading
        ctx.set_source_rgba(r, g, b, 0.07); ctx.rectangle(x0, y0, x1 - x0, y1 - y0); ctx.fill()
        line(x0, y0, x0, y1, 1.4, 0.35)
        line(x1, y0, x1, y1, 1.4, 0.35)
        line(S * 0.08, y1, S * 0.92, y1, 1.6, 0.5)
        # Shimmering critical line Re(s) = 1/2
        pulse = 0.75 + 0.25 * math.sin(tt * 3.5)
        line(xc, y0 - 12, xc, y1 + 10, 4.5, 0.35 * pulse, (1.0, 0.86, 0.42))
        line(xc, y0 - 12, xc, y1 + 10, 2.0, 0.95, (1.0, 0.95, 0.78))
        # Animated Hardy Z-function wave oscillating along the critical line
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.72); ctx.set_line_width(2.2)
        for j in range(120):
            u = j / 119.0
            yy = mix(y1 - 8, y0 + 8, u)
            tval = 10.0 + 34.0 * u
            # Approximate oscillatory profile crossing zero at first 6 Riemann zeros
            z = math.sin((tval - 14.13) * 0.55) * math.cos((tval - 21.02) * 0.22)
            xx = xc + S * 0.18 * z * math.sin(u * math.pi)
            ctx.line_to(xx, yy) if j else ctx.move_to(xx, yy)
        ctx.stroke()
        # First 6 famous non-trivial zeros lighting up sequentially
        zeros = [14.13, 21.02, 25.01, 30.42, 32.94, 37.59]
        shown = min(len(zeros), 1 + int(tt * 2.2))
        set_font(ctx, LATIN, bold=False); ctx.set_font_size(19)
        for k_ in range(shown):
            u = (zeros[k_] - 10.0) / 34.0
            zy = mix(y1 - 8, y0 + 8, u)
            ring = ((tt * 1.4 + k_ * 0.3) % 1.0)
            ctx.set_source_rgba(1.0, 0.86, 0.48, (1 - ring) * 0.8); ctx.set_line_width(1.8)
            ctx.arc(xc, zy, 5 + 18 * ring, 0, 6.283); ctx.stroke()
            dot(xc, zy, 5.5, 1.0, (1.0, 0.98, 0.90))
            if k_ in (0, 2, 5):
                ctx.set_source_rgba(r, g, b, 0.75); ctx.move_to(xc + 16, zy + 6); ctx.show_text(f"t={zeros[k_]:.2f}")
        set_font(ctx, MATH_FONT, bold=False); ctx.set_font_size(27)
        ctx.set_source_rgba(1.0, 0.92, 0.68, 0.98); ctx.move_to(S * 0.08, S * 0.11); ctx.show_text("ζ(½ + it) = 0")
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(22)
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.50, S * 0.11); ctx.show_text("全部非平凡零点")
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(23)
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.95); ctx.move_to(S * 0.14, S * 0.91); ctx.show_text("Re(s) = 1/2 · 1700 万行 Lean ✓")

    elif kind == "math_dec":
        # OpenAI December 2026 rapid-fire drops + Science Breakthrough of the Year
        items = ["abc 猜想", "广义黎曼 ERH", "Beal 猜想 $1M", "Schanuel 猜想", "Mumford–Tate", "Science 年度第一"]
        n = min(len(items), 1 + int(tt * 2.8))
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(25)
        for i, lab in enumerate(items):
            cx_, cy_ = S * (0.04 + 0.48 * (i % 2)), S * (0.10 + 0.26 * (i // 2))
            on = i < n
            hi = i == 5
            c_box = (1.0, 0.86, 0.42) if (hi and on) else col
            ctx.set_source_rgba(*c_box, 0.95 if on else 0.22); ctx.set_line_width(2.5 if on else 1.2)
            ctx.rectangle(cx_, cy_, S * 0.44, S * 0.19); ctx.stroke()
            if on and hi:
                ctx.set_source_rgba(1.0, 0.86, 0.42, 0.12); ctx.rectangle(cx_, cy_, S * 0.44, S * 0.19); ctx.fill()
            ctx.set_source_rgba(*c_box, 0.98 if on else 0.3)
            ctx.move_to(cx_ + 14, cy_ + S * 0.115); ctx.show_text(lab)
            if on and not hi:
                ctx.set_line_width(3.5); ctx.move_to(cx_ + S * 0.36, cy_ + S * 0.095)
                ctx.line_to(cx_ + S * 0.385, cy_ + S * 0.125); ctx.line_to(cx_ + S * 0.42, cy_ + S * 0.065); ctx.stroke()

    elif kind == "bsd":
        # Birch and Swinnerton-Dyer Conjecture: elliptic curve y² = x³ − x + 1 + chord-tangent group law
        xc, yc, sc = S * 0.46, S * 0.50, S * 0.15
        line(S * 0.06, yc, S * 0.94, yc, 1.2, 0.35)
        line(xc, S * 0.20, xc, S * 0.82, 1.2, 0.35)
        xs = np.linspace(-1.3247, 2.2, 240)
        ys_sq = np.maximum(xs**3 - xs + 1.0, 0.0)
        ys = np.sqrt(ys_sq)
        prog = float(smooth(tt / 1.4))
        k_end = max(2, int(len(xs) * prog))
        ctx.set_source_rgba(1.0, 0.88, 0.54, 0.95); ctx.set_line_width(3.2)
        for sign in (1.0, -1.0):
            for j in range(k_end):
                px, py = xc + xs[j] * sc, yc - sign * ys[j] * sc
                ctx.line_to(px, py) if j else ctx.move_to(px, py)
            ctx.stroke()
        # Rational points P=(-1,1), Q=(0,1) -> secant hits R=(1,1) -> reflect to P+Q=(1,-1)
        if tt > 0.9:
            kp = float(smooth((tt - 0.9) / 0.8))
            P = (xc - 1.0 * sc, yc - 1.0 * sc)
            Q = (xc + 0.0 * sc, yc - 1.0 * sc)
            R = (xc + 1.0 * sc, yc - 1.0 * sc)
            PQ = (xc + 1.0 * sc, yc + 1.0 * sc)
            line(P[0] - 25, P[1], mix(P[0], R[0] + 25, kp), R[1], 2.0, 0.75 * kp, (1.0, 0.92, 0.7))
            dot(*P, 6.5, kp, (1.0, 0.98, 0.9))
            dot(*Q, 6.5, kp, (1.0, 0.98, 0.9))
            if kp > 0.6:
                k2 = (kp - 0.6) / 0.4
                dot(*R, 6.5, k2, (1.0, 0.98, 0.9))
                ctx.set_dash([5, 5]); line(*R, *PQ, 1.8, 0.7 * k2); ctx.set_dash([])
                dot(*PQ, 7.5, k2, (1.0, 0.82, 0.35))
        set_font(ctx, MATH_FONT, bold=False); ctx.set_font_size(26)
        ctx.set_source_rgba(1.0, 0.92, 0.68, 0.98); ctx.move_to(S * 0.06, S * 0.12); ctx.show_text("rank E(ℚ) = ord L(E, 1)")
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(22)
        ctx.set_source_rgba(r, g, b, 0.85); ctx.move_to(S * 0.06, S * 0.92); ctx.show_text("y² = x³ − x + 1 · 893 页预印本 + Lean")

    elif kind == "vonneumann":
        set_font(ctx, SERIF, bold=True)
        def box(x, y, w, h, label, hi, sub=None):
            ctx.set_source_rgba(r, g, b, 0.95 if hi else 0.5); ctx.set_line_width(3 if hi else 1.8)
            ctx.rectangle(x, y, w, h); ctx.stroke()
            ctx.set_font_size(30); e = ctx.text_extents(label)
            ctx.move_to(x + (w - e.x_advance) / 2, y + h / 2 + (0 if sub else 11)); ctx.show_text(label)
            if sub:
                ctx.set_font_size(22); e2 = ctx.text_extents(sub)
                ctx.set_source_rgba(r, g, b, 0.75); ctx.move_to(x + (w - e2.x_advance) / 2, y + h / 2 + 32); ctx.show_text(sub)
        phase = int(tt * 1.2) % 3
        ctx.set_source_rgba(r, g, b, 0.3); ctx.set_line_width(1.2)
        ctx.rectangle(S * 0.06, S * 0.05, S * 0.88, S * 0.42); ctx.stroke()
        ctx.set_font_size(22); ctx.set_source_rgba(r, g, b, 0.7); ctx.move_to(S * 0.09, S * 0.1); ctx.show_text("中央处理器")
        ctrl, alu = (S * 0.1, S * 0.15, S * 0.36, S * 0.24), (S * 0.54, S * 0.15, S * 0.36, S * 0.24)
        mem = (S * 0.24, S * 0.56, S * 0.52, S * 0.2)
        box(*ctrl, "控制器", phase == 0); box(*alu, "运算器", phase == 1); box(*mem, "存储器", phase == 2, sub="程序 + 数据")
        box(S * 0.03, S * 0.84, S * 0.26, S * 0.12, "输入", False); box(S * 0.71, S * 0.84, S * 0.26, S * 0.12, "输出", False)
        paths = [((ctrl[0] + ctrl[2] / 2, mem[1]), (ctrl[0] + ctrl[2] / 2, ctrl[1] + ctrl[3])),
                 ((ctrl[0] + ctrl[2], ctrl[1] + ctrl[3] / 2), (alu[0], alu[1] + alu[3] / 2)),
                 ((alu[0] + alu[2] / 2, alu[1] + alu[3]), (alu[0] + alu[2] / 2, mem[1]))]
        for k_, ((x0, y0), (x1, y1)) in enumerate(paths):
            line(x0, y0, x1, y1, 2.5 if k_ == phase else 1.2, 0.9 if k_ == phase else 0.35)
            if k_ == phase:
                f = (tt * 1.2) % 1.0
                dot(mix(x0, x1, f), mix(y0, y1, f), 7, 1.0)
        line(S * 0.16, S * 0.84, S * 0.32, S * 0.76, 1.4, 0.45)
        line(S * 0.68, S * 0.76, S * 0.84, S * 0.84, 1.4, 0.45)

    elif kind == "backprop":
        layers = [[(S * 0.15, S * (0.25 + 0.25 * i)) for i in range(3)],
                  [(S * 0.5, S * (0.18 + 0.21 * i)) for i in range(4)],
                  [(S * 0.85, S * (0.38 + 0.24 * i)) for i in range(2)]]
        phase = (tt % 2.6) / 2.6
        back = phase > 0.5
        f = (phase - 0.5) * 2 if back else phase * 2
        for l in range(2):
            for i, (x0, y0) in enumerate(layers[l]):
                for j, (x1, y1) in enumerate(layers[l + 1]):
                    w = 1 + 2.5 * ((i * 7 + j * 3 + int(tt / 2.6)) % 4) / 3
                    line(x0, y0, x1, y1, w, 0.3)
                    if not back and l == int(f * 2 - 1e-9):
                        ff = f * 2 - l
                        dot(mix(x0, x1, ff), mix(y0, y1, ff), 3.5, 0.95)
                    if back and l == 1 - int(f * 2 - 1e-9):
                        ff = 1 - (f * 2 - (1 - l))
                        dot(mix(x0, x1, ff), mix(y0, y1, ff), 3.5, 0.95, hx("#e8432e"))
        for l in layers:
            for x, y in l:
                dot(x, y, 10, 0.95)

    elif kind == "xor":
        pts = [(0.3, 0.3, 1), (0.7, 0.7, 1), (0.3, 0.7, 0), (0.7, 0.3, 0)]
        ang = 0.5 + tt * 0.9
        c0 = (0.5 + 0.1 * math.sin(tt * 1.3), 0.5 + 0.1 * math.cos(tt * 1.1))
        dx, dy = math.cos(ang), math.sin(ang)
        line((c0[0] - 1.5 * dx) * S, (c0[1] - 1.5 * dy) * S, (c0[0] + 1.5 * dx) * S, (c0[1] + 1.5 * dy) * S, 2.5, 0.8)
        side = [(dx * (y - c0[1]) - dy * (x - c0[0])) > 0 for x, y, _ in pts]
        wrong = [sd != bool(c) for sd, (_, _, c) in zip(side, pts)]
        if sum(wrong) > 2:
            wrong = [not w_ for w_ in wrong]
        for (x, y, c), wr in zip(pts, wrong):
            if c:
                dot(x * S, y * S, 18, 0.95)
            else:
                ctx.set_source_rgba(r, g, b, 0.95); ctx.set_line_width(4); ctx.arc(x * S, y * S, 16, 0, 2 * math.pi); ctx.stroke()
            if wr:
                ctx.set_source_rgba(0.91, 0.26, 0.18, 0.95); ctx.set_line_width(5)
                ctx.move_to(x * S - 26, y * S - 26); ctx.line_to(x * S + 26, y * S + 26)
                ctx.move_to(x * S + 26, y * S - 26); ctx.line_to(x * S - 26, y * S + 26); ctx.stroke()

    elif kind == "gan":
        face = ["00111100", "01000010", "10100101", "10000001", "10100101", "10011001", "01000010", "00111100"]
        tgt = np.array([[int(ch) for ch in row] for row in face], float)
        set_font(ctx, SERIF, bold=True)
        def label(s_, x, y, size, a=0.9, c=None):
            ctx.set_font_size(size); e = ctx.text_extents(s_)
            ctx.set_source_rgba(*(c if c is not None else col), a); ctx.move_to(x - e.x_advance / 2, y); ctx.show_text(s_)
        def sample(x, y, cell, q, seed):
            v = mix(np.random.default_rng(seed).uniform(0, 1, (8, 8)), tgt, q)
            for i in range(8):
                for j in range(8):
                    ctx.set_source_rgba(r, g, b, 0.08 + 0.85 * v[j, i]); ctx.rectangle(x + i * cell, y + j * cell, cell - 1, cell - 1); ctx.fill()
        ctx.set_source_rgba(r, g, b, 0.7); ctx.set_line_width(2.5)
        ctx.rectangle(S * 0.03, S * 0.3, S * 0.25, S * 0.2); ctx.stroke()
        ctx.rectangle(S * 0.72, S * 0.3, S * 0.25, S * 0.2); ctx.stroke()
        label("生成器", S * 0.155, S * 0.42, 30); label("造假", S * 0.155, S * 0.25, 26, 0.6)
        label("判别器", S * 0.845, S * 0.42, 30); label("识假", S * 0.845, S * 0.25, 26, 0.6)
        per = 1.1
        k, ph = int(tt / per), (tt % per) / per
        q = min(1.0, 0.08 + 0.24 * k)
        sample(mix(S * 0.3, S * 0.52, float(smooth(ph / 0.55))), S * 0.31, S * 0.022, q, k)
        if ph > 0.55:
            ok = q > 0.8
            label("真" if ok else "假", S * 0.845, S * 0.66, 56, 1.0, col if ok else (0.91, 0.26, 0.18))
        for j in range(min(k, 6)):
            sample(S * (0.04 + 0.155 * j), S * 0.78, S * 0.015, min(1.0, 0.08 + 0.24 * j), j)

    elif kind == "resnet":
        n = int(8 + 144 * float(smooth(tt / 2.2)))
        cols, cell, rowh = 16, S * 0.054, S * 0.074
        x0, y0 = S * 0.07, S * 0.1
        def pos(i):
            r_, c_ = divmod(i, cols)
            return x0 + (cols - 1 - c_ if r_ % 2 else c_) * cell, y0 + r_ * rowh
        for i in range(n):
            x, y = pos(i)
            ctx.set_source_rgba(r, g, b, 0.75); ctx.rectangle(x, y, cell * 0.62, cell * 0.62); ctx.fill()
            if i % 2 == 0 and i + 2 < n and i // cols == (i + 2) // cols:
                x2, _ = pos(i + 2)
                ctx.set_source_rgba(r, g, b, 0.45); ctx.set_line_width(1.6)
                ctx.move_to(x + cell * 0.31, y)
                ctx.curve_to(x + cell * 0.31, y - rowh * 0.42, x2 + cell * 0.31, y - rowh * 0.42, x2 + cell * 0.31, y); ctx.stroke()
        px, py = pos(int(tt * 30) % max(n, 1))
        dot(px + cell * 0.31, py + cell * 0.31, 7, 1.0)
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(56)
        lab = f"{n} 层"; e = ctx.text_extents(lab)
        ctx.set_source_rgba(r, g, b, 1.0); ctx.move_to(S * 0.95 - e.x_advance, S * 0.97); ctx.show_text(lab)

    elif kind == "cloze":
        sents = [("床前明月光", 3, "月日灯"), ("疑是地上霜", 4, "霜雪光"), ("举头望明月", 4, "月星日")]
        per = 1.7
        k, ph = int(tt / per) % 3, (tt % per) / per
        chars, m, cands = sents[k]
        bw, gap = S * 0.15, S * 0.03
        x0, y0 = (S - 5 * bw - 4 * gap) / 2, S * 0.3
        set_font(ctx, SERIF, bold=False)
        xm = x0 + m * (bw + gap) + bw / 2
        for i in range(5):
            if i == m:
                continue
            xi = x0 + i * (bw + gap) + bw / 2
            w_ = 0.35 + 0.5 * math.sin(tt * 4 + i) ** 2
            ctx.set_source_rgba(r, g, b, (0.25 + 0.5 * w_) * min(1.0, ph / 0.3)); ctx.set_line_width(2)
            ctx.move_to(xi, y0 - 6); ctx.curve_to(xi, y0 - S * 0.14, xm, y0 - S * 0.14, xm, y0 - 6); ctx.stroke()
        for i, ch in enumerate(chars):
            x = x0 + i * (bw + gap)
            ctx.set_source_rgba(r, g, b, 0.9 if i == m else 0.4); ctx.set_line_width(3 if i == m else 1.6)
            if i == m:
                ctx.set_dash([8, 6])
            ctx.rectangle(x, y0, bw, bw); ctx.stroke(); ctx.set_dash([])
            s_, a_ = (ch, 1.0) if (i != m or ph > 0.6) else ("？", 0.5)
            ctx.set_font_size(58); e = ctx.text_extents(s_)
            ctx.set_source_rgba(r, g, b, a_); ctx.move_to(x + (bw - e.x_advance) / 2, y0 + bw * 0.74); ctx.show_text(s_)
        for j, (cc, pr) in enumerate(zip(cands, (0.82, 0.11, 0.05))):
            y = S * 0.6 + j * S * 0.11
            ctx.set_font_size(40); ctx.set_source_rgba(r, g, b, 0.9); ctx.move_to(S * 0.12, y + S * 0.06); ctx.show_text(cc)
            ctx.set_source_rgba(r, g, b, 0.3 + 0.6 * pr)
            ctx.rectangle(S * 0.24, y + S * 0.015, S * 0.66 * pr * float(smooth(min(1.0, ph / 0.5))), S * 0.05); ctx.fill()

    elif kind == "params":
        items = [("GPT-1", 0.117, "1.17 亿", 0.2, S * 0.02), ("GPT-2", 1.5, "15 亿", 0.8, S * 0.2), ("GPT-3", 175.0, "1750 亿", 1.4, S * 0.4)]
        base = S * 0.74
        set_font(ctx, SERIF, bold=True)
        for name, pc, lab, t0, x in items:
            k = float(smooth((tt - t0) / (1.0 if pc > 100 else 0.4)))
            if k <= 0:
                continue
            side = max(4.0, S * 0.56 * math.sqrt(pc / 175.0) * k)
            ctx.set_source_rgba(r, g, b, 0.9 if pc > 100 else 0.75); ctx.rectangle(x, base - side, side, side); ctx.fill()
            ctx.set_font_size(26); ctx.set_source_rgba(r, g, b, min(1.0, k * 2)); ctx.move_to(x, base + 38); ctx.show_text(name)
            ctx.set_font_size(26); ctx.set_source_rgba(r, g, b, 0.75 * min(1.0, k * 2)); ctx.move_to(x, base + 76); ctx.show_text(lab)
        line(S * 0.02, base, S * 0.98, base, 1.5, 0.5)

    elif kind == "computer":
        sx0, sy0, sw, sh = S * 0.06, S * 0.08, S * 0.88, S * 0.6
        ctx.set_source_rgba(r, g, b, 0.8); ctx.set_line_width(3); ctx.rectangle(sx0, sy0, sw, sh); ctx.stroke()
        line(S * 0.5, sy0 + sh, S * 0.5, S * 0.76, 3, 0.6); line(S * 0.36, S * 0.76, S * 0.64, S * 0.76, 3, 0.6)
        field = (sx0 + sw * 0.08, sy0 + sh * 0.12, sw * 0.62, sh * 0.15)
        btns = [(sx0 + sw * (0.08 + 0.3 * i), sy0 + sh * 0.42, sw * 0.24, sh * 0.16) for i in range(3)]
        rows = [(sx0 + sw * 0.08, sy0 + sh * (0.7 + 0.1 * i), sw * (0.8 - 0.15 * i), sh * 0.04) for i in range(3)]
        seg = 0.9
        targets = [(field[0] + field[2] * 0.5, field[1] + field[3] * 0.5)] + [(bx + bw_ / 2, by + bh_ / 2) for bx, by, bw_, bh_ in btns]
        order = [0, 1, 3, 2]
        i_, ph = int(tt / seg), (tt % seg) / seg
        a0, a1 = targets[order[(i_ - 1) % 4]], targets[order[i_ % 4]]
        cx_, cy_ = mix(a0[0], a1[0], float(smooth(ph / 0.6))), mix(a0[1], a1[1], float(smooth(ph / 0.6)))
        for j, (bx, by, bw_, bh_) in enumerate([field] + btns):
            hot = j == order[i_ % 4] and ph > 0.6
            ctx.set_source_rgba(r, g, b, 0.95 if hot else 0.45); ctx.set_line_width(3 if hot else 1.6)
            ctx.rectangle(bx, by, bw_, bh_); ctx.stroke()
            if hot:
                ctx.set_source_rgba(r, g, b, 0.18); ctx.rectangle(bx, by, bw_, bh_); ctx.fill()
        for bx, by, bw_, bh_ in rows:
            ctx.set_source_rgba(r, g, b, 0.3); ctx.rectangle(bx, by, bw_, bh_); ctx.fill()
        for c_ in range(int(tt * 5) % 13):
            ctx.set_source_rgba(r, g, b, 0.85); ctx.rectangle(field[0] + 10 + c_ * 16, field[1] + field[3] * 0.3, 11, field[3] * 0.4); ctx.fill()
        if ph > 0.6:
            k = (ph - 0.6) / 0.4
            ctx.set_source_rgba(r, g, b, 1 - k); ctx.set_line_width(2.5); ctx.arc(a1[0], a1[1], 6 + 30 * k, 0, 2 * math.pi); ctx.stroke()
        ctx.set_source_rgba(1, 0.98, 0.94, 1.0)
        ctx.move_to(cx_, cy_); ctx.line_to(cx_, cy_ + 34); ctx.line_to(cx_ + 9, cy_ + 26); ctx.line_to(cx_ + 16, cy_ + 40)
        ctx.line_to(cx_ + 21, cy_ + 37); ctx.line_to(cx_ + 14, cy_ + 24); ctx.line_to(cx_ + 25, cy_ + 23); ctx.close_path(); ctx.fill()

    elif kind == "sandbox":
        bx, by, bw_, bh_ = S * 0.06, S * 0.3, S * 0.46, S * 0.46
        crack_t = 2.2
        ctx.set_source_rgba(r, g, b, 0.85); ctx.set_line_width(3.5); ctx.rectangle(bx, by, bw_, bh_); ctx.stroke()
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(28)
        ctx.move_to(bx, by - 16); ctx.show_text("测试沙盒")
        hx_, hy_ = S * 0.84, S * 0.14
        dot(hx_, hy_, 16, 0.9)
        ctx.set_source_rgba(r, g, b, 0.9); ctx.arc(hx_, hy_ + 52, 30, math.pi, 2 * math.pi); ctx.fill()
        ctx.set_font_size(26); e = ctx.text_extents("研究员"); ctx.move_to(hx_ - e.x_advance / 2, hy_ + 92); ctx.show_text("研究员")
        if tt < crack_t:
            u, v = (tt * 0.9) % 2, (tt * 1.3) % 2
            px = bx + 20 + (bw_ - 40) * (u if u < 1 else 2 - u)
            py = by + 20 + (bh_ - 40) * (v if v < 1 else 2 - v)
            dot(px, py, 9, 1.0)
        else:
            k = float(smooth((tt - crack_t) / 0.6))
            cr = [(bx + bw_, by + bh_ * 0.28), (bx + bw_ - 12, by + bh_ * 0.38), (bx + bw_ + 9, by + bh_ * 0.48),
                  (bx + bw_ - 8, by + bh_ * 0.58), (bx + bw_ + 6, by + bh_ * 0.7)]
            ctx.set_source_rgba(0.91, 0.26, 0.18, 0.95); ctx.set_line_width(4)
            ctx.move_to(*cr[0])
            for q_ in cr[1 : 1 + int(round(k * 4))]:
                ctx.line_to(*q_)
            ctx.stroke()
            px = mix(bx + bw_ - 24, S * 0.66, float(smooth((tt - crack_t - 0.3) / 0.6)))
            dot(px, by + bh_ * 0.5, 9, 1.0)
            ke = float(smooth((tt - crack_t - 0.9) / 0.9))
            if ke > 0:
                ex, ey = mix(S * 0.66, hx_ - 22, ke), mix(by + bh_ * 0.5, hy_ + 130, ke)
                ctx.set_source_rgba(r, g, b, 1.0); ctx.set_line_width(2.5)
                ctx.rectangle(ex - 26, ey - 17, 52, 34); ctx.stroke()
                ctx.move_to(ex - 26, ey - 17); ctx.line_to(ex, ey + 4); ctx.line_to(ex + 26, ey - 17); ctx.stroke()

    elif kind == "robot":
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(30)
        ctx.set_source_rgba(r, g, b, min(1.0, tt / 0.4)); ctx.move_to(S * 0.06, S * 0.1); ctx.show_text("「把香蕉放进碗里」")
        tbl = S * 0.82
        line(S * 0.02, tbl, S * 0.98, tbl, 2.5, 0.6)
        base = (S * 0.14, tbl)
        ban0, bowl = (S * 0.5, tbl - 14), (S * 0.8, tbl - 30)
        ph = (tt % 3.6) / 3.6
        if ph < 0.3:
            tgt, held = (mix(S * 0.3, ban0[0], ph / 0.3), mix(S * 0.4, ban0[1] - 20, ph / 0.3)), False
        elif ph < 0.4:
            tgt, held = (ban0[0], ban0[1] - 20), True
        elif ph < 0.75:
            k = float(smooth((ph - 0.4) / 0.35))
            tgt, held = (mix(ban0[0], bowl[0], k), mix(ban0[1] - 20, bowl[1] - 70, k) - 60 * math.sin(math.pi * k)), True
        else:
            tgt, held = (bowl[0], bowl[1] - 70), False
        L1, L2 = S * 0.36, S * 0.34
        dxa, dya = tgt[0] - base[0], tgt[1] - base[1]
        dd = min(L1 + L2 - 1, math.hypot(dxa, dya))
        a2 = math.acos(max(-1, min(1, (dd * dd - L1 * L1 - L2 * L2) / (2 * L1 * L2))))
        a1 = math.atan2(dya, dxa) - math.atan2(L2 * math.sin(a2), L1 + L2 * math.cos(a2))
        ex_, ey_ = base[0] + L1 * math.cos(a1), base[1] + L1 * math.sin(a1)
        line(*base, ex_, ey_, 9, 0.85); line(ex_, ey_, *tgt, 7, 0.85)
        dot(*base, 14, 0.9); dot(ex_, ey_, 9, 0.9)
        line(tgt[0] - 12, tgt[1], tgt[0] - 12, tgt[1] + 18, 4, 0.9); line(tgt[0] + 12, tgt[1], tgt[0] + 12, tgt[1] + 18, 4, 0.9)
        bpos = (tgt[0], tgt[1] + 22) if held else (ban0 if ph < 0.4 else (bowl[0], bowl[1] - 4))
        ctx.set_source_rgba(r, g, b, 1.0); ctx.set_line_width(9)
        ctx.arc(bpos[0], bpos[1] - 24, 26, 0.35, math.pi - 0.35); ctx.stroke()
        ctx.set_line_width(3); ctx.arc(bowl[0], bowl[1] - 10, 46, 0, math.pi); ctx.stroke()
        line(bowl[0] - 50, bowl[1] - 10, bowl[0] + 50, bowl[1] - 10, 3, 0.9)
        for j, (ox, oy) in enumerate(((S * 0.3, tbl - 18), (S * 0.62, tbl - 22))):
            ctx.set_source_rgba(r, g, b, 0.45); ctx.rectangle(ox - 18, oy - 18 - 8 * j, 36, 36 + 8 * j); ctx.fill()

    elif kind == "metr":
        pts = [("GPT-4", 2023.2, 3.5, "3.5 分钟"), ("Claude 3.7", 2025.15, 60, ""), ("o3", 2025.29, 121, ""),
               ("GPT-5", 2025.6, 214, ""), ("Opus 4.5", 2025.9, 320, "5 小时 20 分")]
        xo = lambda yr: S * (0.24 + 0.7 * (yr - 2023.0) / 3.1)
        yo = lambda m_: S * (0.84 - 0.68 * (math.log10(m_) - math.log10(2)) / (math.log10(500) - math.log10(2)))
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(22)
        for m_, lab in ((3, "3 分钟"), (10, "10 分钟"), (60, "1 小时"), (300, "5 小时")):
            line(S * 0.24, yo(m_), S * 0.97, yo(m_), 1, 0.18)
            ctx.set_source_rgba(r, g, b, 0.6); e = ctx.text_extents(lab); ctx.move_to(S * 0.22 - e.x_advance, yo(m_) + 7); ctx.show_text(lab)
        for yr in (2023, 2024, 2025, 2026):
            ctx.set_source_rgba(r, g, b, 0.6); e = ctx.text_extents(str(yr)); ctx.move_to(xo(yr) - e.x_advance / 2, S * 0.92); ctx.show_text(str(yr))
        n = min(len(pts), 1 + int(tt * 1.5))
        ctx.set_source_rgba(r, g, b, 0.85); ctx.set_line_width(3)
        for i in range(n):
            x, y = xo(pts[i][1]), yo(pts[i][2])
            ctx.line_to(x, y) if i else ctx.move_to(x, y)
        ctx.stroke()
        for i in range(n):
            name, yr, m_, val = pts[i]
            x, y = xo(yr), yo(m_)
            dot(x, y, 9 if val else 6, 1.0)
            if val:
                ctx.set_source_rgba(r, g, b, 0.9); ctx.set_font_size(26)
                if i == 0:
                    ctx.move_to(x + 16, y + 8); ctx.show_text(f"{name}  {val}")
                else:
                    e = ctx.text_extents(name); ctx.move_to(x - e.x_advance - 16, y - 34); ctx.show_text(name)
                    e = ctx.text_extents(val); ctx.move_to(x - e.x_advance - 16, y + 2); ctx.show_text(val)

    elif kind == "math10":
        areas = ["球堆积", "纠错码", "群论构造", "猜想反例", "计算下限", "量子博弈", "格点难题", "体积猜想", "拉姆齐数", "极值图论"]
        n = min(10, int(tt * 4))
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(28)
        for i, lab in enumerate(areas):
            cx_, cy_ = S * (0.05 + 0.47 * (i % 2)), S * (0.06 + 0.18 * (i // 2))
            on = i < n
            ctx.set_source_rgba(r, g, b, 0.9 if on else 0.2); ctx.set_line_width(2 if on else 1.2)
            ctx.rectangle(cx_, cy_, S * 0.43, S * 0.14); ctx.stroke()
            ctx.move_to(cx_ + 16, cy_ + S * 0.09); ctx.show_text(lab)
            if on:
                ctx.set_line_width(4); ctx.move_to(cx_ + S * 0.33, cy_ + S * 0.07)
                ctx.line_to(cx_ + S * 0.36, cy_ + S * 0.1); ctx.line_to(cx_ + S * 0.41, cy_ + S * 0.04); ctx.stroke()

    elif kind.startswith("bars:"):
        d_ = BARS[kind[5:]]
        items, vmax = d_["items"], d_["vmax"]
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(27)
        ctx.set_source_rgba(r, g, b, 0.75); ctx.move_to(S * 0.03, S * 0.1); ctx.show_text(d_["unit"])
        n = len(items)
        top, rowh = S * 0.2, min(S * 0.24, S * 0.66 / n)
        x0, wmax = S * 0.34, S * 0.46
        for i, (lab, v, disp) in enumerate(items):
            k = float(smooth((tt - 0.2 - 0.5 * i) / 0.7))
            hi = i == n - 1
            y = top + i * rowh
            set_font(ctx, SERIF, bold=hi)
            ctx.set_font_size(28); ctx.set_source_rgba(r, g, b, 1.0 if hi else 0.7)
            e = ctx.text_extents(lab); ctx.move_to(x0 - 14 - e.x_advance, y + rowh * 0.5); ctx.show_text(lab)
            bw_ = max(3.0, wmax * v / vmax * k)
            ctx.set_source_rgba(r, g, b, 0.95 if hi else 0.4); ctx.rectangle(x0, y + rowh * 0.18, bw_, rowh * 0.46); ctx.fill()
            ctx.set_font_size(34 if hi else 28); ctx.set_source_rgba(r, g, b, k)
            ctx.move_to(x0 + bw_ + 12, y + rowh * 0.53); ctx.show_text(disp)
        if d_.get("ref"):
            rv, rl = d_["ref"]
            xr = x0 + wmax * rv / vmax
            ctx.set_source_rgba(r, g, b, 0.7); ctx.set_line_width(2); ctx.set_dash([7, 6])
            ctx.move_to(xr, top - 6); ctx.line_to(xr, top + n * rowh + 6); ctx.stroke(); ctx.set_dash([])
            set_font(ctx, SERIF, bold=False); ctx.set_font_size(23)
            e = ctx.text_extents(rl); ctx.move_to(min(S - e.x_advance - 4, xr - e.x_advance / 2), top + n * rowh + 34); ctx.show_text(rl)

    elif kind == "elo":
        xo = lambda h_: S * (0.08 + 0.84 * h_ / 72)
        yo = lambda e_: S * (0.84 - 0.66 * e_)
        curve = lambda h_: 0.92 / (1 + math.exp(-(h_ - 28) / 8))
        lee = curve(36)
        line(S * 0.08, S * 0.84, S * 0.94, S * 0.84, 1.6, 0.6)
        ctx.set_source_rgba(r, g, b, 0.6); ctx.set_line_width(2); ctx.set_dash([7, 6])
        ctx.move_to(S * 0.08, yo(lee)); ctx.line_to(S * 0.94, yo(lee)); ctx.stroke(); ctx.set_dash([])
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(24)
        ctx.move_to(S * 0.1, yo(lee) + 32); ctx.show_text("击败李世石的那一版")
        for h_, lab in ((0, "0"), (36, "36 小时"), (72, "72 小时")):
            e = ctx.text_extents(lab); ctx.move_to(min(S * 0.98 - e.x_advance, max(0, xo(h_) - e.x_advance / 2)), S * 0.92); ctx.show_text(lab)
        hn = 72 * float(smooth(tt / 2.4))
        ctx.set_source_rgba(r, g, b, 1.0); ctx.set_line_width(4)
        for j in range(61):
            h_ = hn * j / 60
            ctx.line_to(xo(h_), yo(curve(h_))) if j else ctx.move_to(xo(0), yo(curve(0)))
        ctx.stroke()
        dot(xo(hn), yo(curve(hn)), 8, 1.0)
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(28)
        if hn >= 36:
            dot(xo(36), yo(lee), 7, 0.9); ctx.move_to(xo(36) - 150, yo(lee) - 20); ctx.show_text("超过它")
        if hn >= 71.5:
            ctx.set_font_size(40); e = ctx.text_extents("100 : 0"); ctx.move_to(S * 0.94 - e.x_advance, yo(curve(72)) - 26); ctx.show_text("100 : 0")

    elif kind == "voice":
        ph, mid = tt % 3.4, S * 0.42
        def wave(xa, xb, seed, prog):
            amps = np.random.default_rng(seed).uniform(0.25, 1.0, 40)
            for j in range(int(40 * prog)):
                x = xa + (xb - xa) * j / 40
                h_ = S * 0.16 * amps[j] * math.sin(math.pi * j / 40) ** 0.5
                line(x, mid - h_, x, mid + h_, 4, 0.9)
        wave(S * 0.03, S * 0.4, 1, min(1.0, ph / 1.0))
        if ph > 1.0:
            g0, g1 = S * 0.42, S * 0.58
            ctx.set_source_rgba(r, g, b, 0.8); ctx.set_line_width(2)
            ctx.move_to(g0, mid - S * 0.22); ctx.line_to(g0, mid - S * 0.26); ctx.line_to(g1, mid - S * 0.26); ctx.line_to(g1, mid - S * 0.22); ctx.stroke()
            set_font(ctx, SERIF, bold=True); ctx.set_font_size(40)
            e = ctx.text_extents("0.32 秒"); ctx.move_to((g0 + g1) / 2 - e.x_advance / 2, mid - S * 0.3); ctx.show_text("0.32 秒")
        if ph > 1.25:
            wave(S * 0.6, S * 0.97, 2, min(1.0, (ph - 1.25) / 1.0))
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(28)
        ctx.set_source_rgba(r, g, b, 0.8); ctx.move_to(S * 0.12, S * 0.72); ctx.show_text("你说话")
        if ph > 1.25:
            ctx.move_to(S * 0.68, S * 0.72); ctx.show_text("AI 回答")

    elif kind == "world":
        hz = S * 0.44
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(28)
        ctx.set_source_rgba(r, g, b, min(1.0, tt / 0.4)); ctx.move_to(S * 0.04, S * 0.1); ctx.show_text("「雪山脚下的小镇」")
        line(0, hz, S, hz, 1.5, 0.6)
        sp = tt * 0.45
        for i in range(14):
            z = ((i / 14.0) - sp) % 1.0
            line(0, hz + (S - hz) * z**2.2, S, hz + (S - hz) * z**2.2, 1.2, 0.15 + 0.6 * z)
        for j in range(-7, 8):
            line(S / 2 + j * S * 0.015, hz, S / 2 + j * S * 0.2, S, 1.0, 0.3)
        for m in range(5):
            mx = S * (0.1 + 0.2 * m)
            ctx.set_source_rgba(r, g, b, 0.35); ctx.move_to(mx - S * 0.12, hz); ctx.line_to(mx, hz - S * (0.08 + 0.05 * (m % 2))); ctx.line_to(mx + S * 0.12, hz); ctx.fill()
        rng_ = np.random.default_rng(3)
        for _ in range(12):
            z0, xo = rng_.uniform(0, 1), rng_.choice([-1, 1]) * rng_.uniform(0.25, 1.0)
            z = (z0 + sp * 0.6) % 1.0
            sc = z**2.2
            x, y, h_ = S / 2 + xo * S * 0.55 * (0.05 + sc), hz + (S - hz) * sc, S * (0.01 + 0.28 * sc)
            ctx.set_source_rgba(r, g, b, 0.25 + 0.7 * z); ctx.rectangle(x - h_ * 0.3, y - h_, h_ * 0.6, h_); ctx.fill()
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(24)
        ctx.set_source_rgba(r, g, b, 0.85); e = ctx.text_extents("实时生成 · 24 帧/秒"); ctx.move_to(S * 0.96 - e.x_advance, S * 0.97); ctx.show_text("实时生成 · 24 帧/秒")

    elif kind in ("video", "video_av"):
        n, fw, fh, y0 = 4, S * 0.21, S * 0.3, S * 0.18
        ctx.set_source_rgba(r, g, b, 0.45); ctx.set_line_width(2)
        ctx.rectangle(S * 0.02, y0 - S * 0.06, S * 0.96, fh + S * 0.12); ctx.stroke()
        for k in range(14):
            for yy in (y0 - S * 0.045, y0 + fh + S * 0.02):
                ctx.rectangle(S * (0.04 + 0.068 * k), yy, S * 0.03, S * 0.02); ctx.fill()
        shown = min(n, int(tt * 1.6) + 1)
        for i in range(n):
            x = S * (0.04 + 0.235 * i)
            ctx.set_source_rgba(r, g, b, 0.85 if i < shown else 0.15); ctx.set_line_width(2); ctx.rectangle(x, y0, fw, fh); ctx.stroke()
            if i < shown:
                k = float(smooth((tt * 1.6 - i) / 0.6))
                hy = y0 + fh * 0.72
                line(x + 2, hy, x + fw - 2, hy, 1.5, 0.6 * k)
                dot(x + fw * 0.8, y0 + fh * 0.22, 9, 0.6 * k)
                fx = x + fw * (0.2 + 0.18 * i)
                dot(fx, hy - fh * 0.24, 6, k); line(fx, hy - fh * 0.2, fx, hy - fh * 0.07, 3, k)
                sw = 7 if i % 2 else -7
                line(fx, hy - fh * 0.07, fx - sw, hy, 3, k); line(fx, hy - fh * 0.07, fx + sw, hy, 3, k)
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(24)
        if kind == "video_av":
            for i in range(min(3, shown)):
                ctx.set_source_rgba(r, g, b, 0.8); ctx.move_to(S * (0.06 + 0.235 * i), y0 + fh + S * 0.12); ctx.show_text(f"镜头 {i + 1}")
            mid = S * 0.76
            for j in range(int(60 * min(1.0, tt / 2.0))):
                x = S * 0.04 + S * 0.92 * j / 60
                h_ = S * 0.06 * (0.3 + 0.7 * abs(math.sin(j * 0.7 + tt * 3)) * (0.5 + 0.5 * math.sin(j * 0.21)))
                line(x, mid - h_, x, mid + h_, 3, 0.85)
            ctx.set_source_rgba(r, g, b, 0.8); ctx.move_to(S * 0.04, S * 0.92); ctx.show_text("声音和画面一起生成")
        else:
            ctx.set_source_rgba(r, g, b, 0.8); ctx.move_to(S * 0.04, S * 0.72); ctx.show_text("一句话 → 一段视频")

    elif kind == "genome":
        # AlphaGenome: 1M DNA base-pairs double helix + live regulatory mutation peak scanner
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(24)
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.04, S * 0.09); ctx.show_text("1,000,000 DNA 碱基 · 调控预测")
        x0, x1, mid = S * 0.06, S * 0.94, S * 0.36
        amp = S * 0.13
        n_bp = 30
        scan = (tt * 0.38) % 1.15
        scan_x = x0 + (x1 - x0) * min(1.0, scan)
        for i in range(n_bp):
            u = i / (n_bp - 1)
            x = x0 + (x1 - x0) * u
            ph = u * 3.4 * math.pi - tt * 2.2
            y1 = mid + amp * math.sin(ph)
            y2 = mid - amp * math.sin(ph)
            z = math.cos(ph)
            near_scan = max(0.0, 1.0 - abs(x - scan_x) / (S * 0.12))
            col_r = (0.35, 0.86, 1.0) if near_scan > 0.3 else (r, g, b)
            line(x, y1, x, y2, 1.8 + 1.5 * near_scan, (0.28 + 0.45 * abs(z)) + 0.25 * near_scan, col_r)
            dot(x, y1, 3.5 + 1.5 * max(0.0, z), 0.55 + 0.4 * max(0.0, z), col_r)
            dot(x, y2, 3.5 + 1.5 * max(0.0, -z), 0.55 + 0.4 * max(0.0, -z), col_r)
        for sgn in (1.0, -1.0):
            ctx.set_source_rgba(r, g, b, 0.85); ctx.set_line_width(2.6)
            for j in range(80):
                u = j / 79.0
                x = x0 + (x1 - x0) * u
                y = mid + sgn * amp * math.sin(u * 3.4 * math.pi - tt * 2.2)
                ctx.line_to(x, y) if j else ctx.move_to(x, y)
            ctx.stroke()
        base_y = S * 0.80
        line(x0, base_y, x1, base_y, 1.4, 0.45)
        ctx.set_source_rgba(0.35, 0.86, 1.0, 0.9); ctx.set_line_width(2.6)
        for j in range(90):
            u = j / 89.0
            x = x0 + (x1 - x0) * u
            if x > scan_x:
                break
            pk = (
                0.85 * math.exp(-((u - 0.34) / 0.045) ** 2)
                + 0.55 * math.exp(-((u - 0.62) / 0.06) ** 2)
                + 0.95 * math.exp(-((u - 0.78) / 0.035) ** 2)
                + 0.12 * abs(math.sin(u * 29.0))
            )
            y = base_y - S * 0.20 * pk
            ctx.line_to(x, y) if j else ctx.move_to(x, y)
        ctx.stroke()
        ctx.set_source_rgba(0.45, 0.92, 1.0, 0.55); ctx.set_line_width(1.6)
        ctx.move_to(scan_x, S * 0.16); ctx.line_to(scan_x, base_y + 8); ctx.stroke()
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(22)
        ctx.set_source_rgba(r, g, b, 0.82); ctx.move_to(x0, S * 0.93); ctx.show_text("26 项变异评估中 25 项达到或超越外部模型")

    elif kind == "humanoid":
        # Embodied humanoid robot performing precision factory assembly & balance control
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(24)
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.04, S * 0.09); ctx.show_text("人形机器人：进产线 · 全身控制")
        ground = S * 0.84
        line(S * 0.05, ground, S * 0.95, ground, 1.8, 0.45)
        ctx.set_source_rgba(r, g, b, 0.38); ctx.set_line_width(2.0)
        ctx.rectangle(S * 0.58, S * 0.58, S * 0.34, S * 0.06); ctx.stroke()
        line(S * 0.63, S * 0.64, S * 0.63, ground, 2.0, 0.35)
        line(S * 0.87, S * 0.64, S * 0.87, ground, 2.0, 0.35)
        cyc = (tt * 0.65) % 1.0
        reach = float(smooth(min(1.0, cyc * 2.0))) * (1.0 - float(smooth(max(0.0, (cyc - 0.6) / 0.4))))
        pelvis = (S * 0.36, S * 0.54)
        chest = (S * 0.38 + 12 * reach, S * 0.34)
        head = (chest[0] + 4 * reach, chest[1] - S * 0.085)
        for side, dx in ((-1, -24), (1, 22)):
            knee = (pelvis[0] + dx * 0.7 + 5 * reach * side, S * 0.69)
            foot = (pelvis[0] + dx, ground)
            line(*pelvis, *knee, 4.5, 0.85); line(*knee, *foot, 4.5, 0.85)
            dot(*knee, 5, 0.95); dot(*foot, 4.5, 0.8)
        line(*pelvis, *chest, 6.0, 0.92); dot(*pelvis, 6, 0.95); dot(*chest, 6.5, 0.95)
        ctx.set_source_rgba(r, g, b, 0.9); ctx.set_line_width(3.0)
        ctx.arc(head[0], head[1], 18, 0, 2 * math.pi); ctx.stroke()
        line(head[0] + 4, head[1] - 3, head[0] + 15, head[1] - 3, 3.2, 0.95, (0.45, 0.90, 1.0))
        hand = (mix(S * 0.50, S * 0.68, reach), mix(S * 0.46, S * 0.52, reach))
        elbow = ((chest[0] + hand[0]) * 0.5 - 10, (chest[1] + hand[1]) * 0.5 + 16)
        line(*chest, *elbow, 4.2, 0.95); line(*elbow, *hand, 4.2, 0.95)
        dot(*elbow, 5, 1.0); dot(*hand, 6, 1.0, (1.0, 0.86, 0.42))
        px_ = mix(S * 0.69, S * 0.80, float(smooth(max(0.0, (cyc - 0.35) / 0.45))))
        py_ = mix(S * 0.50, S * 0.52, reach)
        ctx.set_source_rgba(1.0, 0.86, 0.42, 0.9); ctx.rectangle(px_ - 12, py_ - 12, 24, 24); ctx.stroke()
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(22)
        ctx.set_source_rgba(r, g, b, 0.82); ctx.move_to(S * 0.05, S * 0.94); ctx.show_text("宇树进厂与春晚武术 · Atlas 产线部署")

    elif kind == "trillion_open":
        # Open-weight trillion-parameter surge (DeepSeek-V4 / Qwen3.8-2.4T / Kimi K3)
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(24)
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.04, S * 0.10); ctx.show_text("万亿参数开源与国产旗舰集群")
        models = [
            ("DeepSeek-V4", "原生多模态 · 极低推理成本", 0.78, (0.38, 0.78, 1.0)),
            ("Qwen3.8-2.4T", "2.4 万亿参数 · 开放权重", 0.92, (0.96, 0.80, 0.38)),
            ("Kimi K3", "2.8 万亿 MoE · 百万上下文", 1.00, (0.72, 0.62, 1.0)),
        ]
        for i, (nm, sub, frac, mc) in enumerate(models):
            k = float(smooth((tt - 0.15 - 0.45 * i) / 0.65))
            y = S * (0.25 + 0.24 * i)
            set_font(ctx, SERIF, bold=True); ctx.set_font_size(27)
            ctx.set_source_rgba(*mc, k); ctx.move_to(S * 0.05, y); ctx.show_text(nm)
            set_font(ctx, SERIF, bold=False); ctx.set_font_size(21)
            ctx.set_source_rgba(r, g, b, 0.78 * k); ctx.move_to(S * 0.05, y + 32); ctx.show_text(sub)
            bar_w = S * 0.86 * frac * k
            ctx.set_source_rgba(*mc, 0.22 * k); ctx.rectangle(S * 0.05, y + 46, S * 0.86, 10); ctx.fill()
            ctx.set_source_rgba(*mc, 0.92 * k); ctx.rectangle(S * 0.05, y + 46, bar_w, 10); ctx.fill()
            dot(S * 0.05 + bar_w, y + 51, 5.5 * k, k, mc)

    elif kind == "physics_sci":
        # Quantitative science & physics calculation workbench (BootLoops + Gemini 4 + Feynman loops)
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(24)
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.04, S * 0.09); ctx.show_text("定量物理与多学科科学计算")
        cx, cy = S * 0.50, S * 0.48
        for k_i in range(3):
            ang = tt * (0.7 + 0.25 * k_i) + k_i * math.pi / 3.0
            rx, ry = S * 0.34, S * 0.13
            ctx.save(); ctx.translate(cx, cy); ctx.rotate(ang)
            ctx.set_source_rgba(r, g, b, 0.55); ctx.set_line_width(2.2)
            for j in range(65):
                th = 2 * math.pi * j / 64.0
                px, py = rx * math.cos(th), ry * math.sin(th)
                ctx.line_to(px, py) if j else ctx.move_to(px, py)
            ctx.stroke()
            # Orbiting particle
            pth = tt * (2.6 + 0.5 * k_i) + k_i * 2.1
            dot(rx * math.cos(pth), ry * math.sin(pth), 6.0, 0.95, (1.0, 0.86, 0.42))
            ctx.restore()
        # Feynman loop core
        ctx.set_source_rgba(1.0, 0.86, 0.42, 0.9); ctx.set_line_width(2.8)
        ctx.arc(cx, cy, 24 + 3 * math.sin(tt * 4), 0, 2 * math.pi); ctx.stroke()
        dot(cx, cy, 8, 1.0, (1.0, 0.96, 0.88))
        set_font(ctx, SERIF, bold=False); ctx.set_font_size(22)
        ctx.set_source_rgba(r, g, b, 0.82); ctx.move_to(S * 0.05, S * 0.92); ctx.show_text("AI 构建精确物理工具 · 跨学科科研加速")
