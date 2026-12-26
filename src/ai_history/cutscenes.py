"""Seven illustrated interludes. All diagrams are drawn in the camera's own space.

Character sprites live under per-character subdirectories in `assets/characters/`
(see `assets/characters/README.md` for CC BY-NC-SA 4.0 attribution).
A profile shot leads into a matching frontal shot, with a moving foreground wipe.
"""

from __future__ import annotations

import math
from functools import lru_cache

import cairo
import numpy as np
from PIL import Image

from .config import CHAR_DIR, LATIN, RenderSpec, hx
from .data_loader import date_label
from .graphics import surf_from, text

TAU = math.tau
PAPER = hx("#fff6e5")
GOLD = hx("#ffda8b")

# Subject, profile, frontal pose, look direction, ink, light, closing annotation.
SCENES = {
    "chatgpt_awaken": ("ChatGPT", "chatgpt/vortex", "chatgpt/awaken", 1,
                       "#102d38", "#97e9d2", "对话示例  ·  根据提示生成文字"),
    "deepseek_r1": ("DeepSeek-R1", "deepseek/dive", "deepseek/strike", 1,
                    "#102646", "#74cdff", "24点示例  ·  先凑出三分之一"),
    "gemini_imo": ("Gemini Deep Think", "gemini/think", "gemini/star", -1,
                   "#231f48", "#c6b2ff", "IMO 2025  ·  解出五题，35分达到金牌线"),
    "gemini_genome": ("AlphaGenome", "gemini/think", "gemini/star", -1,
                      "#092d36", "#68e4cf", "Google DeepMind  ·  调控信号预测示意"),
    "chatgpt_ns": ("Navier-Stokes 方程", "chatgpt/vortex", "chatgpt/awaken", 1,
                   "#102535", "#8bd8ff", "OpenAI  ·  带光滑外力的反例仍待评估"),
    "claude_riemann": ("Claude  ·  黎曼猜想", "claude/open", "claude/riemann", -1,
                       "#402021", "#ffad83", "Lean核验通过  ·  学术评议仍在继续"),
    "chatgpt_bsd": ("BSD秩猜想", "chatgpt/vortex", "chatgpt/awaken", 1,
                    "#28223e", "#f3cd8e", "OpenAI  ·  有理数域上的秩猜想预印本"),
}


def ramp(t, lo=0.0, hi=1.0):
    v = min(1.0, max(0.0, (t - lo) / (hi - lo)))
    return v * v * (3 - 2 * v)


def stroke(c, points, color, width=2, alpha=1):
    it = iter(points)
    c.move_to(*next(it))
    for pt in it:
        c.line_to(*pt)
    c.set_source_rgba(*color, alpha)
    c.set_line_width(width)
    c.stroke()


def point(c, x, y, color, r=6, a=1):
    c.arc(x, y, r, 0, TAU)
    c.set_source_rgba(*color, a)
    c.fill()


def label(c, s, x, y, size, color=PAPER, alpha=1, **kw):
    text(c, s, x, y, size, color, alpha, align="center", **kw)


@lru_cache(maxsize=12)
def portrait(name, height):
    path = CHAR_DIR / (name + ".png")
    if not path.is_file():
        return None
    with Image.open(path) as im:
        im.thumbnail((height, height), Image.Resampling.LANCZOS)
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255
    return surf_from(rgba[..., :3], rgba[..., 3], dither=False)


def actor(c, u, spec, scene, accent):
    """A moving strip of light masks the cut, without dissolving two faces together."""
    _, profile, front, direction, *_ = scene
    reverse = u >= 0.57
    # Deliberately crop at the skirt. Keep both eye lines level across the cut.
    h = 1660 if reverse else 1900
    surf = portrait(front if reverse else profile, round(h * spec.scale))
    if surf is None:
        return
    zoom = (1.0 + 0.05 * (1 - u)) * h / surf.get_height()
    x = (352 if reverse else 328) - 210 * (1 - ramp(u, 0, 0.24)) + 30 * u
    y = (112 if reverse else 60) + 16 * math.cos(u * TAU)
    c.save()
    if spec.orient == "landscape":
        # Soft horizontal fade keeps wide outstretched wings clear of the right-hand diagram zone
        c.push_group()
        c.translate(x, y)
        c.scale(zoom * (1 if reverse else direction), zoom)
        c.set_source_surface(surf, -surf.get_width() / 2, 0)
        c.get_source().set_filter(cairo.FILTER_BILINEAR)
        c.paint()
        grp = c.pop_group()
        fade_mask = cairo.LinearGradient(710, 0, 815, 0)
        fade_mask.add_color_stop_rgba(0.0, 1, 1, 1, 1.0)
        fade_mask.add_color_stop_rgba(1.0, 1, 1, 1, 0.0)
        c.set_source(grp)
        c.mask(fade_mask)
    else:
        c.translate(x, y)
        c.scale(zoom * (1 if reverse else direction), zoom)
        c.set_source_surface(surf, -surf.get_width() / 2, 0)
        c.get_source().set_filter(cairo.FILTER_BILINEAR)
        c.paint()
    c.restore()
    if 0.48 < u < 0.66:
        mid = (u - .57) / .09
        xx = 370 + mid * 1280
        wash = cairo.LinearGradient(xx - 655, 0, xx + 655, 160)
        for k, a in ((0, 0), (.27, .94), (.36, 1), (.68, 1), (.91, .04), (1, 0)):
            wash.add_color_stop_rgba(k, *hx(scene[4]), a)
        c.rectangle(0, 0, 800, spec.logical_h)
        c.set_source(wash)
        c.fill()
        for j in range(5):
            xx = 320 + mid * 830 + 12 * j * j
            stroke(c, [(xx, 0), (xx - 154, 1120)], accent, 2 + j * .6, .48 * (1-mid**2) / (1+j))


def conversation(c, u, ink):
    # As words arrive the sea described in the response takes shape.
    text(c, "用一句话写夜晚的海。", -440, -148, 40, ink, ramp(u, .04, .17))
    answer = "潮水把月亮轻轻推上岸。"
    n = min(len(answer), int(max(0, u - .19) * 21))
    ext = text(c, answer[:n], -440, -43, 60, PAPER, bold=True)
    if 0.11 < u and n < len(answer):
        stroke(c, [(ext.x_advance - 434, -92), (ext.x_advance - 434, -40)], ink, 3)
    moon = ramp(u, .27, .74)
    point(c, 184, 249 - 155 * moon, GOLD, 64, moon)
    for j in range(18):
        path = []
        for i in range(111):
            x = i * 9 - 495
            y = 138 + j * 8 + (15 + 7 * math.sin(j * .35)) * math.sin(x * .014 + u * 6 + j * .27)
            y += 11 * math.sin(x * .025 - u * 6 + j * .09)
            path.append((x, y))
        stroke(c, path, ink, 2.1, (.85 - j * .038) * ramp(u, .11 + j * .01, .47 + j * .01))
        if j < 12:
            k = 75 + int(3 * math.sin(4 * j + u * 6))
            stroke(c, path[k-4:k+5], GOLD, 3, .9 * moon)


def arithmetic(c, u, ink):
    label(c, "用 3、3、8、8 算出 24", 0, -173, 41, ink)
    # Grouping is made explicit as operands collapse into their result.
    nodes = [(-305, -85, "8"), (-92, -85, "3"), (100, -85, "8"), (294, -85, "3"),
             (197, 22, "8 ÷ 3"), (52, 122, "3 − 8 ÷ 3"), (-125, 234, "8 ÷ (3 − 8 ÷ 3) = 24")]
    for i, (x, y, s) in enumerate(nodes):
        a = ramp(u, .08 + .16 * max(i-3, 0), .22 + .16 * max(i-3, 0))
        if i >= 4 and a > 0:
            for child in ((2, 3), (1, 4), (0, 5))[i-4]:
                x0, y0, _ = nodes[child]
                target = (x + (x0 - x) * (1-a), y0 + 16 + (y - y0 - 65) * a)
                stroke(c, [(x0, y0 + 16), target], ink, 2, .68)
                point(c, *target, ink, 4)
        label(c, s, x, y, 54 if i == 6 else 44, GOLD if i == 6 else PAPER, a, bold=True)
        if i == 5:
            text(c, "= ⅓", x+114, y, 44, ink, a)


def geometry(c, u, ink):
    # Circumcircle construction, a teaching illustration, not an IMO problem.
    r, cy = 221, 10
    pts = [(r * math.cos(t), cy + r * math.sin(t)) for t in (-1.95, .40, 2.55)]
    for i, (x, y) in enumerate(pts):
        xx, yy = pts[(i+1) % 3]
        p = ramp(u, .02 + i * .07, .20 + i * .07)
        stroke(c, [(x, y), (x + (xx-x)*p, y + (yy-y)*p)], PAPER, 3.5)
        dx, dy = (x + xx) / 2, (y + yy) / 2 - cy
        k = ramp(u, .25 + i * .05, .46 + i * .05)
        c.set_dash([9, 7])
        stroke(c, [(dx * 1.5, cy + dy * 1.5), (dx * (1.5-2*k), cy + dy * (1.5-2*k))], ink, 2, k)
        c.set_dash([])
        point(c, x, y, GOLD, 6, p)
        label(c, "ABC"[i], x*1.16, y*1.15+10, 32, PAPER, p, font=LATIN)
    a = ramp(u, .44, .87)
    th = -1.95 + TAU * a
    c.arc(0, cy, r, -1.95, th)
    c.set_line_width(3)
    c.set_source_rgb(*GOLD)
    c.stroke()
    point(c, 0, cy, GOLD, 7, ramp(u, .35, .5))
    tip = (r * math.cos(th), cy + r * math.sin(th))
    stroke(c, [(0, cy), tip], GOLD, 2, .8 * ramp(u,.44,.5))
    point(c, *tip, GOLD, 8, ramp(u,.44,.5))
    label(c, "作图示例", 375, 234, 26, ink, .85)
    label(c, "外接圆", 375, 190, 34, GOLD, a)


def genome(c, u, ink):
    # Rotating double helix, projected with depth-sorted phosphates above a signal track.
    scan = ramp(u, .10, .84)
    for i in range(61):
        x, th = -450 + i * 15, i * .265 - u * 4.6
        h, z = 100 * math.sin(th), math.cos(th)
        stroke(c, [(x, -70-h), (x, -70+h)], ink, 2, .24 + .26 * (x < scan * 900 - 450))
        for sign in sorted((-1, 1), key=lambda s: s*z):
            color = GOLD if sign < 0 else ink
            point(c, x, -70 + sign*h, color, 6.6 + sign*z*2, .75 + .25 * sign*z)
    stroke(c, [(-450, 220), (450, 220)], PAPER, 1.5, .4)
    for i in range(int(scan*180)):
        v = i / 180
        peak = sum(a * math.exp(-((v-x)/w)**2) for a,x,w in ((52,.18,.053),(128,.424,.032),(87,.72,.067), (60,.84,.022)))
        x = -450 + i * 5
        stroke(c, [(x, 220), (x, 214 - peak * (.85+.15*math.cos(i*1.6)))], ink, 3, .82)
    x = -450 + scan*900
    stroke(c, [(x, -215), (x, 235)], PAPER, 2.5, .9)
    point(c, x, 220, PAPER, 5)
    text(c, "DNA", -450, -213, 31, ink, font=LATIN)
    text(c, "预测信号", -450, 87, 27, PAPER)


def flow(c, u, ink):
    # Lagrangian tracers in a smooth illustrative vortex. Never a simulation of the proof.
    for j in range(52):
        track = []
        for i in range(125):
            x, y = i * 8 - 490, (j - 25.5) * 9
            th = (1.8 + u * 4.8) * math.exp(-((x-30)**2+y*y)/34500)
            track.append((30 + (x-30)*math.cos(th) - y*math.sin(th),
                          (x-30)*math.sin(th) + y*math.cos(th)))
        stroke(c, track, ink, 1.7, .17 + .27 * (1 + math.sin(j * .7)) / 2)
        k = int((u * 98 + j * 53.2) % 118)
        stroke(c, track[k:k+7], GOLD if j % 6 == 0 else PAPER, 2.5, .88)
    label(c, "涡旋示意", 385, 279, 26, ink)



def zeros(c, u, ink):
    # Six tabulated positive ordinates. Dots are examples, not evidence of universality.
    values = (14.1347, 21.0220, 25.0109, 30.4249, 32.9351, 37.5862)
    limit = ramp(u, .11, .84)
    c.set_source_rgba(*ink, .055)
    c.rectangle(-244, -212, 488, 452)
    c.fill()
    for x, lab in ((-244, "0"), (0, "½"), (244, "1")):
        stroke(c, [(x, 240), (x, -212)], ink, 2, .4)
        label(c, lab, x, 282, 32, PAPER, font=LATIN)
    stroke(c, [(-370, 240), (370, 240)], PAPER, 1.6, .75)
    text(c, "Re(s)", 300, 281, 30, PAPER, font=LATIN)
    text(c, "临界线", -204, -152, 35, GOLD, ramp(u, .2, .5))
    text(c, "Re(s) = ½", -204, -91, 37, GOLD, ramp(u, .25, .55), font=LATIN)
    y = 240 - 452 * limit
    stroke(c, [(0, 240), (0, y)], GOLD, 3.6)
    for v in values:
        yy = 240 - v*11.3
        a = ramp(yy-y+10, 0, 22)
        point(c, 0, yy, PAPER, 6, a)
        text(c, f"½ + {v:.4f} i", 28, yy+8, 23, PAPER, a, font=LATIN)
    point(c, 0, y, GOLD, 9)
    text(c, "非平凡零点示例", -226, 182, 26, ink)


def curve(c, u, ink):
    # Two symmetric branches of the illustrative real curve, joined at their real root.
    t = np.linspace(0, 1, 145)
    xs = -1.324717957 + 3.55 * t**2
    ys = np.sqrt(np.maximum(0, xs**3 - xs + 1))
    stroke(c, [(-425, 0), (425, 0)], PAPER, 1.5, .36)
    stroke(c, [(-42, 230), (-42, -230)], PAPER, 1.5, .36)
    end = max(2, int(145 * ramp(u, .02, .52)))
    for sign in (-1,1):
        branch = [(-42 + 156*x, sign*80*y) for x,y in zip(xs[:end],ys[:end])]
        stroke(c, branch, ink, 4)
        point(c, *branch[-1], PAPER, 4)
    label(c, "y² = x³ − x + 1", -236, -158, 42, GOLD, ramp(u,.04,.25), font=LATIN)
    label(c, "曲线上的有理点示例", -246, 201, 27, PAPER, .84)
    for i, (x, y) in enumerate(((-1,1), (0,1), (1,1), (1,-1), (0,-1), (-1,-1))):
        a = ramp(u, .29+.082*i, .40+.082*i)
        point(c, -42 + x*156, -80*y, GOLD, 8*a)
        point(c, -42 + x*156, -80*y, GOLD, 22*a, .20*a)


DIAGRAMS = {
    "chatgpt_awaken": conversation, "deepseek_r1": arithmetic,
    "gemini_imo": geometry, "gemini_genome": genome,
    "chatgpt_ns": flow, "claude_riemann": zeros, "chatgpt_bsd": curve,
}


def draw_cutscene(ctx: cairo.Context, t: float, cs: dict, spec: RenderSpec) -> None:
    u = (t - cs["t0"]) / (cs["t1"] - cs["t0"])
    opacity = ramp(u, 0, .098) * (1 - ramp(u, .905, 1))
    if opacity <= 0:
        return
    scene = SCENES[cs["kind"]]
    title, _, _, _, base, hue, note = scene
    accent = hx(hue)
    ctx.save()
    ctx.push_group()
    ctx.set_source_rgb(*hx("#070d17"))
    ctx.paint()
    vertical = spec.orient == "portrait"
    # Recompose around the diagram for portrait exports instead of stretching the scene.
    cx, cy = (540, 1370) if vertical else (1300, 546)
    g = cairo.RadialGradient(375, 444, 20, 440, 465, 1500)
    g.add_color_stop_rgb(0, *(hx(base)*1.7))
    g.add_color_stop_rgb(.46, *hx(base))
    g.add_color_stop_rgb(1, *hx("#070c17"))
    ctx.set_source(g)
    ctx.paint()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    # Moving field behind the performer, with a shared horizon into the figure.
    for j in range(32):
        ctx.move_to(-10, 130+j*27)
        ctx.curve_to(460, 100+22*j, 440+160*u, 1230-j*38, 1170+j*35, 1130)
        ctx.set_source_rgba(*accent, .065)
        ctx.set_line_width(1.7)
        ctx.stroke()
    ctx.save()
    if vertical:
        ctx.rectangle(0, 0, 1080, 906)
        ctx.clip()
        ctx.translate(170, 0)
    if spec.show_characters:
        actor(ctx, u, spec, scene, accent)
    else:
        cx, cy = spec.logical_w / 2, spec.logical_h / 2
    ctx.restore()

    shade = cairo.LinearGradient(0, 620, 0, 970)
    shade.add_color_stop_rgba(0, *hx("#090d18"), 0)
    shade.add_color_stop_rgba(1, *hx("#090d18"), .92 if vertical else .7)
    ctx.set_source(shade)
    ctx.rectangle(0, 620, spec.logical_w, spec.logical_h-620)
    ctx.fill()
    # The main diagram and its labels occupy the same unwarped coordinate space.
    ctx.save()
    ctx.translate(cx, cy)
    if not spec.show_characters and not vertical:
        ctx.scale(1.07, 1.07)
    a = ramp(u, .03, .19)
    tag = date_label(cs["date"]).strftime("%Y  ·  %m  ·  %d")
    label(ctx, tag, 0, -425, 30, accent, a, font=LATIN, bold=True)
    label(ctx, title, 0, -323 + (1-a)*25, 74, PAPER, a, bold=True)
    DIAGRAMS[cs["kind"]](ctx, u, accent)
    line = 380 * ramp(u, .26, .68)
    stroke(ctx, [(-line, 342), (line, 342)], accent, 1.4, .45)
    label(ctx, note, 0, 413, 36, PAPER, ramp(u, .23, .41))
    ctx.restore()
    ctx.pop_group_to_source()
    ctx.paint_with_alpha(opacity)
    ctx.restore()
