"""Algorithm & mathematical breakthrough visualizations rendered in the info window (native 4K vector)."""

from __future__ import annotations

import math

import cairo
import numpy as np

from .config import LATIN, MATH_FONT, SERIF, hx, mix, smooth
from .fonts import set_font
from .graphics import diffusion_arrays, surf_from, text

VS = 470  # Logical drawing canvas size; rendered at VS * scale (940x940 in 4K)

BARS = {
    "gpt4": dict(unit="模拟律师考试 · 成绩百分位", vmax=100, items=[("GPT-3.5", 10, "约 10%"), ("GPT-4", 90, "约 90%")]),
    "o1": dict(unit="AIME 2024 · 单次答题正确率", vmax=100, items=[("GPT-4o", 12, "12%"), ("o1", 74, "74%")]),
    "r1": dict(unit="AIME 2024 · 单次答题正确率", vmax=100, items=[("DeepSeek-V3", 39.2, "39.2%"), ("R1", 79.8, "79.8%")]),
    "turing": dict(unit="三方测试 · 被选为真人的比例", vmax=100, ref=(50, "随机猜 50%"),
                   items=[("ELIZA", 23, "23%"), ("GPT-4.5", 73, "73%")]),
    "imo": dict(unit="国际数学奥赛得分（满分 42）", vmax=42, ref=(35, "2025 金牌线"),
                items=[("2024年", 28, "28"), ("2025年", 35, "35")]),
    "icpc": dict(unit="ICPC 2025 世界总决赛（共 12 题）", vmax=12,
                 items=[("Gemini", 10, "10"), ("人类最佳", 11, "11"), ("OpenAI", 12, "12")]),
    "gpt54": dict(unit="OSWorld-Verified · 成功率", vmax=100, ref=(72.4, "人类 72.4%"),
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

    gold, blue = hx("#ffcc73"), hx("#87d9d9")

    def caption(s, x, y, size=30, color=col, a=1):
        text(ctx, s, x, y, size, color, a, align="center")

    if kind in ("neuron", "perceptron"):
        ins = [(S * 0.16, S * (0.20 + 0.18 * i)) for i in range(4)]
        n = (S * 0.57, S * 0.47)
        ws = [0.92, 0.32, 0.78, 0.46] if kind == "perceptron" else [0.62] * 4
        if kind == "perceptron":
            k = smooth((tt - 0.8) / 2.6)
            ws = [mix(0.42, w, k) for w in ws]
        caption("权重自适应调整" if kind == "perceptron" else "阈值触发模型", S * 0.5, S * 0.08, 25, blue, 0.85)
        for (x, y), w in zip(ins, ws):
            edge_c = gold if (kind == "perceptron" and w > 0.65) else blue
            line(x, y, *n, 1.4 + 4.8 * w, 0.30 + 0.35 * w, edge_c)
            for j in range(2):
                f = (tt * 0.85 + j * 0.5 + y / S) % 1.0
                dot(mix(x, n[0], f), mix(y, n[1], f), 4.0, 0.9 * w + 0.1, gold)
            dot(x, y, 9, 0.92, blue)
        fire = 0.5 + 0.5 * math.sin(tt * 3.2)
        dot(*n, 30, 0.22 + 0.45 * fire, gold)
        dot(*n, 15, 1.0, gold if fire > 0.45 else col)
        line(n[0] + 28, n[1], S * 0.90, n[1], 3.0, 0.55 + 0.45 * fire, gold)
        dot(S * 0.90, n[1], 6, 0.6 + 0.4 * fire, gold)
        # Step activation curve
        ctx.set_source_rgba(*blue, 0.72); ctx.set_line_width(2.2)
        bx, by = S * 0.66, S * 0.79
        ctx.move_to(bx, by); ctx.line_to(bx + 42, by); ctx.line_to(bx + 42, by - 42); ctx.line_to(bx + 84, by - 42); ctx.stroke()
        caption("输入", S * 0.16, S * 0.89, 23, blue, 0.82)
        caption("求和/阈值", n[0], S * 0.70, 23, gold, 0.88)
        caption("输出", S * 0.88, n[1] - 20, 23, gold, 0.85)

    elif kind == "turing":
        # Partition wall between interrogator and hidden respondents
        ctx.set_dash([8, 6])
        line(S * 0.5, S * 0.14, S * 0.5, S * 0.86, 2.2, 0.65, gold)
        ctx.set_dash([])
        # Human silhouette on left
        dot(S * 0.23, S * 0.34, 21, 0.92, blue)
        ctx.set_source_rgba(*blue, 0.88); ctx.set_line_width(3.2)
        ctx.arc(S * 0.23, S * 0.62, 40, math.pi * 1.08, math.pi * 1.92); ctx.stroke()
        caption("评审 / 人类", S * 0.23, S * 0.75, 24, blue, 0.9)
        # Terminal / machine on right
        ctx.set_source_rgba(*gold, 0.88); ctx.set_line_width(2.8)
        ctx.rectangle(S * 0.65, S * 0.28, 86, 68); ctx.stroke()
        ctx.set_source_rgba(*gold, 0.20)
        ctx.rectangle(S * 0.68, S * 0.32, 60, 36); ctx.fill()
        line(S * 0.69, S * 0.52, S * 0.82, S * 0.52, 2.4, 0.8, gold)
        caption("机器？人？", S * 0.76, S * 0.75, 24, gold, 0.9)
        caption("纯文字问答隔离", S * 0.5, S * 0.09, 24, col, 0.82)
        for j in range(3):
            f = (tt * 0.45 + j / 3) % 1.0
            going_r = (j % 2 == 0)
            x = mix(S * 0.31, S * 0.66, f if going_r else 1 - f)
            y = S * (0.44 + 0.065 * j)
            dot(x, y, 5.5, 0.95, blue if going_r else gold)
        dot(S * 0.5, S * 0.21 + 5 * math.sin(tt * 2), 6.5, 0.95, gold)

    elif kind == "tree":
        root = (S * 0.5, S * 0.16)
        k = smooth(tt / 3.4)
        lev = [[root]]
        for d in range(1, 4):
            cur = []
            for x, y in lev[-1]:
                for j in (-1, 1):
                    cur.append((x + j * S * 0.42 / (2**d), y + S * 0.21))
            lev.append(cur)
        caption("博弈搜索树 · 剪枝评估", S * 0.5, S * 0.08, 24, blue, 0.85)
        for d in range(1, 4):
            vis = smooth(k * 3 - (d - 1))
            for i, (x, y) in enumerate(lev[d]):
                px, py = lev[d - 1][i // 2]
                line(px, py, mix(px, x, vis), mix(py, y, vis), 1.8, 0.45, blue)
                if vis > 0.95:
                    dot(x, y, 6.5 if d < 3 else 5, 0.82, blue)
        dot(*root, 10, 1.0, gold)
        best = int(tt * 1.4) % 8
        x, y, idx = root[0], root[1], 0
        for d in range(1, 4):
            idx = idx * 2 + ((best >> (3 - d)) & 1)
            nx, ny = lev[d][idx]
            line(x, y, nx, ny, 4.2, 0.95 * k, gold)
            dot(nx, ny, 7.5, 0.95 * k, gold)
            x, y = nx, ny
        caption("每秒评估约两亿步局面", S * 0.5, S * 0.92, 23, gold, 0.85 * k)

    elif kind == "workshop":
        # Themes in the proposal, connected as they enter the discussion.
        for i, topic in enumerate(("语言", "学习", "抽象", "推理")):
            th = i * math.pi / 2 + .16 * math.sin(tt)
            dx, dy = math.cos(th), math.sin(th)
            k = float(smooth((tt - .32*i) / .8))
            line(235+dx*97, 235+dy*54, 235+dx*(97+75*k), 235+dy*(54+76*k), 2, k*.7, gold)
            caption(topic, 235+dx*214, 246+dy*169, 32, col, k)
        caption("人工智能", 235, 249, 42, gold)

    elif kind == "chat":
        for i, (speaker, sentence) in enumerate((("访客", "我总是担心考试。"), ("ELIZA", "为什么担心考试？"))):
            k = float(smooth((tt - 1.7*i)/1.15))
            y = 96 + i*197
            text(ctx, speaker, 20, y, 29, blue if i else gold, min(1,k*5))
            text(ctx, sentence[:round(k*len(sentence))], 20, y+68, 44, col)
            if k > .94:
                line(20+3*44, y+83, 20+7*44, y+83, 3, 1, gold)
        caption("模板对话示意", 235, 451, 23, col, .72)

    elif kind == "sort":
        # Example sorting stages. The paths preserve item identity.
        rows = [(4, 2, 1, 3), (2, 4, 1, 3), (2, 1, 4, 3), (1, 2, 3, 4)]
        for j in range(3):
            a = float(smooth((tt-.4-j*.68)/.64))
            for i,val in enumerate(rows[j]):
                x, y = 52+i*122, 69+j*115
                x1 = 52+rows[j+1].index(val)*122
                color = gold if x != x1 else blue
                line(x, y+20, mix(x, x1, a), y+20+54*a, 3, .68*a, color)
                dot(mix(x, x1, a), y+20+54*a, 4, a, color)
        for j,row in enumerate(rows):
            k = float(smooth((tt-.68*j)/.42))
            for i,val in enumerate(row):
                caption(str(val), 52+i*122, 69+j*115, 44, gold if j==3 else col, k)

    elif kind in ("multimodal", "tools"):
        sources = ("文字", "图像", "音频") if kind=="multimodal" else ("文件", "日历", "数据库")
        for i, label_ in enumerate(sources):
            y = 92+i*143
            k = float(smooth((tt - i*.23)/.5))
            caption(label_, 39, y+10, 28, col, k)
            for j in range(14):
                x = 95 + j*6
                v = 11+22*math.sin(j*.49+tt*3)**2
                if i == 1:
                    for k_ in range(7):
                        dot(x, y+7*(k_-3), 2.6, k*(.95 if k_ >= 3+2*math.cos(j*.5) else .25), gold)
                elif i == 2:
                    line(x, y-v, x, y+v, 3, k*.9, blue)
                elif j < 4:
                    line(95, y-21+j*13, 170-10*(j%3), y-21+j*13, 4, .8*k)
            line(193, y, 340, 235, 2, k*.5)
            f = (tt*.62+i*.33)%1
            dot(193+147*f, mix(y,235,f), 6, k, gold)
        ctx.arc(405,235,68,0,math.tau)
        ctx.set_source_rgba(*blue,.22)
        ctx.fill()
        caption("理解" if kind=="multimodal" else "MCP", 405, 247, 37, blue)
        if kind=="tools":
            caption("连接获准访问的资源", 235, 454, 25)

    elif kind == "rules":
        cols = [S * 0.18, S * 0.5, S * 0.82]
        boxes = [[(cols[0], S * (0.20 + 0.18 * i)) for i in range(4)],
                 [(cols[1], S * (0.29 + 0.18 * i)) for i in range(3)],
                 [(cols[2], S * 0.47)]]
        fire = int(tt * 1.8) % 4
        caption("规则推理引擎 · IF → THEN", S * 0.5, S * 0.08, 24, gold, 0.88)
        for a_, b_ in ((0, 1), (1, 2)):
            for i, (x0, y0) in enumerate(boxes[a_]):
                for j, (x1, y1) in enumerate(boxes[b_]):
                    if (i + j) % 2 == 0 or b_ == 2:
                        active = (a_ == 0 and i == fire) or (a_ == 1 and (fire + i) % 2 == 0)
                        line(x0 + 30, y0, x1 - 30, y1, 2.4 if active else 1.4, 0.92 if active else 0.25, gold if active else blue)
        for c_, bs in enumerate(boxes):
            for i, (x, y) in enumerate(bs):
                hi = (c_ == 0 and i == fire) or c_ == 2
                tone = gold if hi else blue
                ctx.set_source_rgba(*tone, 0.16 if hi else 0.06); ctx.rectangle(x - 30, y - 18, 60, 36); ctx.fill()
                ctx.set_source_rgba(*tone, 0.95 if hi else 0.55)
                ctx.set_line_width(2.4 if hi else 1.6); ctx.rectangle(x - 30, y - 18, 60, 36); ctx.stroke()
        for cx_, lab in ((cols[0], "条件"), (cols[1], "规则库"), (cols[2], "配置")):
            caption(lab, cx_, S * 0.90, 24, col, 0.82)

    elif kind == "selfplay":
        caption("左右互搏 · 时序差分学习", S * 0.5, S * 0.10, 25, blue, 0.88)
        turn = int(tt * 2) % 2
        for i, (x, y, lab) in enumerate(((S * 0.23, S * 0.42, "策略 A"), (S * 0.77, S * 0.42, "策略 B"))):
            hi = (turn == i)
            dot(x, y, 28, 0.22 if hi else 0.08, gold if hi else blue)
            dot(x, y, 20, 0.95 if hi else 0.45, gold if hi else blue)
            caption(lab, x, y + 48, 24, gold if hi else col, 0.9 if hi else 0.6)
        for j in range(4):
            f = (tt * 0.9 + j / 4) % 1.0
            dot(mix(S * 0.29, S * 0.71, f if j % 2 == 0 else 1 - f), S * 0.42 + 24 * math.sin(f * math.pi), 5, 0.95, gold)
        v = 0.5 + 0.36 * (1 - math.exp(-tt / 1.8)) * (0.6 + 0.4 * math.sin(tt * 1.3) ** 2)
        ctx.set_source_rgba(*blue, 0.22); ctx.rectangle(S * 0.14, S * 0.74, S * 0.72, 16); ctx.fill()
        ctx.set_source_rgba(*gold, 0.95); ctx.rectangle(S * 0.14, S * 0.74, S * 0.72 * v, 16); ctx.fill()
        caption("胜率估计随对局逐步校准", S * 0.5, S * 0.89, 23, col, 0.82)

    elif kind == "lstm":
        cx_, cy_ = S * 0.5, S * 0.48
        caption("门控记忆单元", S * 0.5, S * 0.09, 25, gold, 0.88)
        ctx.set_source_rgba(*blue, 0.58); ctx.set_line_width(3.2); ctx.arc(cx_, cy_, S * 0.21, 0, 6.283); ctx.stroke()
        for j in range(5):
            a_ = tt * 1.6 + j * 1.2566
            dot(cx_ + S * 0.21 * math.cos(a_), cy_ + S * 0.21 * math.sin(a_), 5.5 if j else 9.5, 0.95, gold if j == 0 else blue)
        for k_, (x, lab) in enumerate(((S * 0.10, "输入门"), (S * 0.90, "输出门"))):
            gate = 0.5 + 0.5 * math.sin(tt * 2.2 + k_ * 2)
            line(x, cy_, cx_ + (-1 if k_ == 0 else 1) * S * 0.21, cy_, 2 + 4.5 * gate, 0.35 + 0.6 * gate, gold if gate > 0.5 else blue)
            caption(lab, x, cy_ + 36, 22, gold if gate > 0.5 else col, 0.85)
        dot(cx_, cy_, 18, 0.95, gold)
        caption("长期状态", cx_, cy_ + S * 0.30, 23, blue, 0.88)

    elif kind == "conv":
        n = 8
        cell = S * 0.056
        ox, oy = S * 0.06, S * 0.22
        pos = int(tt * 4.5) % ((n - 2) * (n - 2))
        kx, ky = pos % (n - 2), pos // (n - 2)
        caption("滑动卷积核提取局部特征", S * 0.5, S * 0.10, 24, blue, 0.86)
        for i in range(n):
            for j in range(n):
                v = 0.25 + 0.65 * ((i * 3 + j * 5) % 7 == 0 or (i - 4) ** 2 + (j - 3) ** 2 < 5)
                ctx.set_source_rgba(*col, 0.14 + 0.55 * v)
                ctx.rectangle(ox + i * cell, oy + j * cell, cell - 3, cell - 3); ctx.fill()
        ctx.set_source_rgba(*gold, 1.0); ctx.set_line_width(3)
        ctx.rectangle(ox + kx * cell - 2, oy + ky * cell - 2, 3 * cell + 1, 3 * cell + 1); ctx.stroke()
        fx, fy, fc = S * 0.62, S * 0.29, S * 0.052
        for q_ in range(pos + 1):
            i, j = q_ % (n - 2), q_ // (n - 2)
            ctx.set_source_rgba(*blue, 0.85 if q_ < pos else 1.0); ctx.rectangle(fx + i * fc, fy + j * fc, fc - 3, fc - 3); ctx.fill()
        line(ox + (kx + 3) * cell, oy + (ky + 1.5) * cell, fx + kx * fc, fy + ky * fc, 2.0, 0.78, gold)
        caption("输入图像", ox + n * cell / 2, S * 0.82, 23, col, 0.82)
        caption("特征图", fx + (n - 2) * fc / 2, S * 0.82, 23, blue, 0.88)

    elif kind == "layers":
        nl = 1 + min(5, int(tt * 1.4))
        widths_l = (5, 4, 3, 2, 3, 4)
        caption("逐层预训练 · 压缩与重建", S * 0.5, S * 0.09, 24, gold, 0.88)
        for l in range(nl):
            x = S * (0.12 + 0.152 * l)
            cnt = widths_l[l]
            tone = gold if l == 3 else blue
            for i in range(cnt):
                y = S * (0.50 + (i - (cnt - 1) / 2) * 0.13)
                if l < nl - 1:
                    ncnt = widths_l[l + 1]
                    for j in range(ncnt):
                        ny = S * (0.50 + (j - (ncnt - 1) / 2) * 0.13)
                        line(x, y, x + S * 0.152, ny, 1.2, 0.28, blue)
                dot(x, y, 9 if l == 3 else 7.5, 0.95, tone)
        caption("输入", S * 0.12, S * 0.88, 22, col, 0.8)
        if nl >= 4:
            caption("低维编码", S * (0.12 + 0.152 * 3), S * 0.88, 23, gold, 0.92)
        if nl >= 6:
            caption("还原", S * (0.12 + 0.152 * 5), S * 0.88, 22, blue, 0.88)

    elif kind == "mosaic":
        # Small class pictograms make the selection legible at preview size.
        caption("标注示意 · 找出所有树木", 235, 54, 29)
        for i, symbol in enumerate("TMBMTBTBBMTMTBMT"):
            x, y = 71 + i%4*110, 118 + i//4*95
            a = float(smooth((tt-.045*i)/.32))
            active = float(smooth((tt-.85-.10*i)/.45)) if symbol=="T" else 0
            tone = mix(col, gold, active)
            ctx.set_source_rgba(*tone, (.08+.14*active)*a)
            ctx.rectangle(x-50,y-40,100,80)
            ctx.fill()
            if symbol == "T":
                line(x, y+12, x, y+28, 5, a, tone)
                dot(x, y-6, 21, a*.95, tone)
            elif symbol == "M":
                line(x-33, y+17, x-5, y-18, 4, a*.8, blue)
                line(x-5, y-18, x+33, y+17, 4, a*.8, blue)
                line(x-33, y+17, x+33, y+17, 4, a*.8, blue)
            else:
                for dx in (-17,17):
                    ctx.set_line_width(3)
                    ctx.arc(x+dx, y+12, 11, 0, math.tau)
                    ctx.set_source_rgba(*blue, a)
                    ctx.stroke()
                    line(x+dx,y+12,x,y-9,3,a,blue)
                line(x,y-9,x-9,y-9,3,a,blue)
            if active:
                ctx.rectangle(x-50,y-40,100,80)
                ctx.set_source_rgba(*gold,active)
                ctx.set_line_width(3)
                ctx.stroke()

    elif kind == "code":
        fixed = tt >= 1.83
        caption("代码修复示例", 235, 64, 30, blue)
        text(ctx, "def add(a, b):", 22, 151, 43, col, font=LATIN)
        text(ctx, "return  a", 70, 216, 43, col, font=LATIN)
        tone = blue if fixed else hx("#ff9275")
        caption("+" if fixed else "−", 254, 218, 51, tone)
        text(ctx, "b", 291, 216, 43, col, font=LATIN)
        k = float(smooth((tt-.5)/.46)) * (1-float(smooth((tt-1.28)/.42)))
        line(227,230,280,230,4,k,tone)
        line(15,269,455,269,2,.45)
        caption("add(2, 3) == 5",235,343,39)
        a = float(smooth((tt-(2.2 if fixed else .48))/.35))
        caption("测试通过" if fixed else "测试失败",235,422,38,tone,a)

    elif kind == "cnn":
        caption("深层卷积特征逐级抽象", S * 0.5, S * 0.10, 24, gold, 0.88)
        for l in range(5):
            sz = S * (0.40 - 0.065 * l)
            x, y = S * (0.06 + 0.168 * l), S * 0.49 - sz / 2
            tone = mix(blue, gold, l / 4.0)
            for d in range(3):
                ctx.set_source_rgba(*tone, 0.18 + 0.13 * d); ctx.rectangle(x + d * 7, y + d * 7, sz * 0.5, sz); ctx.fill()
            ctx.set_source_rgba(*tone, 0.72); ctx.set_line_width(1.6)
            ctx.rectangle(x + 14, y + 14, sz * 0.5, sz); ctx.stroke()
            f = (tt * 1.2 - l * 0.35) % 2.0
            if f < 1:
                dot(x + sz * 0.25 + 14, y + 14 + sz * f, 5.5, 0.95, gold)
        dot(S * 0.91, S * 0.49, 15, 0.55 + 0.45 * math.sin(tt * 3), gold)
        caption("图像输入", S * 0.14, S * 0.85, 22, blue, 0.85)
        caption("卷积层栈", S * 0.52, S * 0.85, 22, col, 0.82)
        caption("分类", S * 0.90, S * 0.85, 22, gold, 0.92)

    elif kind == "mcts":
        root = (S * 0.5, S * 0.16)
        kids = [(S * (0.14 + 0.144 * i), S * 0.44) for i in range(6)]
        visits = [3, 2, 4, 9, 3, 2]
        grow = 1 + tt * 2.2
        caption("蒙特卡洛树搜索 · 聚焦高胜率分支", S * 0.5, S * 0.08, 23, blue, 0.86)
        for i, (x, y) in enumerate(kids):
            v = visits[i] * (1 + (grow if i == 3 else grow * 0.15))
            hi = (i == 3)
            line(*root, x, y, 1.4 + min(8.5, v * 0.24), 0.92 if hi else 0.32, gold if hi else blue)
            dot(x, y, 8 if hi else 6.5, 0.95 if hi else 0.75, gold if hi else blue)
        best = kids[3]
        for j in range(4):
            gx, gy = best[0] + (j - 1.5) * S * 0.09, S * 0.72
            line(*best, gx, gy, 3.8 if j == 1 else 1.8, 0.9 if j == 1 else 0.45, gold if j == 1 else blue)
            dot(gx, gy, 6.5 if j == 1 else 4.8, 0.95 if j == 1 else 0.75, gold if j == 1 else blue)
        dot(*root, 11, 1.0, gold)
        f = (tt * 0.9) % 1.0
        dot(mix(root[0], best[0], f), mix(root[1], best[1], f), 5.5, 1.0, (1.0, 0.97, 0.85))
        caption("高访问次最优落子", best[0], S * 0.87, 23, gold, 0.9)

    elif kind == "attention":
        words = ["小猫", "困了", "它", "睡着", "了"]
        n, q = len(words), 2
        xs_ = [S * (.5 + .243 * (i - 2)) for i in range(n)]
        caption("「它」指的是谁？", 235, 66, 33)
        focus = float(smooth((tt - .55) / 1.15))
        for j in range(n):
            if j == q:
                continue
            w = mix(.38, (1., .24, 0., .32, .15)[j], focus)
            ctx.set_source_rgba(*gold if j==0 else col, 0.15 + 0.75 * w); ctx.set_line_width(1 + 5 * w)
            x0, x1 = xs_[q], xs_[j]
            ctx.move_to(x0, S * 0.62)
            ctx.curve_to(x0, S * 0.62 - abs(x1 - x0) * 0.88, x1, S * 0.62 - abs(x1 - x0) * 0.88, x1, S * 0.62)
            ctx.stroke()
        for i, x in enumerate(xs_):
            dot(x, S * 0.62, 11 if i == q else 8, 1.0 if i == q else 0.7)
            caption(words[i], x, 352, 35, gold if i in (0, q) else col)
            h = 53 * mix(.4, (1.,.24,.38,.32,.15)[i], focus)
            line(x-26, 436, x+26, 436, 2, .4)
            ctx.set_source_rgba(*gold if i==0 else blue, .8)
            ctx.rectangle(x-20, 436-h, 40, h)
            ctx.fill()

    elif kind == "protein":
        n, k = 26, smooth(tt / 3.4)
        caption("氨基酸链 → 三维结构折叠", S * 0.5, S * 0.10, 24, blue, 0.88)
        pts = []
        for i in range(n):
            a0 = (S * (0.08 + 0.84 * i / (n - 1)), S * 0.50 + 18 * math.sin(i * 1.3))
            ang, rad = i * 0.55, S * (0.08 + 0.24 * (i / n))
            a1 = (S * 0.50 + rad * math.cos(ang), S * 0.50 + rad * math.sin(ang) * 0.78)
            pts.append((mix(a0[0], a1[0], k), mix(a0[1], a1[1], k)))
        ctx.set_source_rgba(*mix(blue, gold, k), 0.72); ctx.set_line_width(3.2)
        ctx.move_to(*pts[0])
        for pt in pts[1:]:
            ctx.line_to(*pt)
        ctx.stroke()
        for i, pt in enumerate(pts):
            dot(*pt, 6 if i % 3 else 9, 0.95, gold if i % 3 == 0 else blue)
        caption("CASP14 中位 GDT 92.4", S * 0.5, S * 0.89, 23, gold, 0.55 + 0.45 * k)

    elif kind == "diffusion":
        img, noise = diffusion_arrays()
        steps = 50
        k = min(steps, int(steps * smooth(tt / 3.05)))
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
        ctx.set_source_rgba(r, g, b, 0.9); ctx.move_to(S * 0.11, S * 0.9); ctx.show_text(f"模拟去噪 · 第{k}步")

    elif kind == "unitdist":
        # The square lattice has exactly 20 horizontal and 20 vertical unit pairs.
        n = min(40, int(tt*16))
        for j in range(40):
            x, y = 65+(j%4)*85, 60+(j%20//4)*85
            if j >= 20:
                x, y = y+5, x-5
            line(x, y, x+85*(j<20), y+85*(j>=20), 3, .92 if j<n else .12, gold)
        for i in range(25):
            dot(65+i%5*85, 60+i//5*85, 7)
        caption(f"方格示例 · 25个点，{n}对等距点", 235, 457, 26)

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
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.95); ctx.move_to(S * 0.08, S * 0.82); ctx.show_text("四维存在性手稿 · 分批核查")
        ctx.set_source_rgba(r, g, b, 0.65); ctx.move_to(S * 0.08, S * 0.91); ctx.show_text("质量间隙仍待解决")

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
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.50, S * 0.11); ctx.show_text("非平凡零点示例")
        set_font(ctx, SERIF, bold=True); ctx.set_font_size(23)
        ctx.set_source_rgba(1.0, 0.86, 0.48, 0.95); ctx.move_to(S * 0.14, S * 0.91); ctx.show_text("临界线  Re(s) = ½")

    elif kind == "bsd":
        # Birch and Swinnerton-Dyer Conjecture: elliptic curve y² = x³ − x + 1 + chord-tangent group law
        xc, yc, sc = S * 0.46, S * 0.50, S * 0.15
        line(S * 0.06, yc, S * 0.94, yc, 1.2, 0.35)
        line(xc, S * 0.20, xc, S * 0.82, 1.2, 0.35)
        xs = np.linspace(-1.324717957, 1.84, 240)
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
        ctx.set_source_rgba(r, g, b, 0.85); ctx.move_to(S * 0.06, S * 0.92); ctx.show_text("示例曲线  y² = x³ − x + 1")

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
        layers = [[(S * 0.16, S * (0.28 + 0.22 * i)) for i in range(3)],
                  [(S * 0.50, S * (0.22 + 0.18 * i)) for i in range(4)],
                  [(S * 0.84, S * (0.39 + 0.22 * i)) for i in range(2)]]
        phase = (tt % 2.6) / 2.6
        back = phase > 0.5
        f = (phase - 0.5) * 2 if back else phase * 2
        caption("误差逐层反传 · 更新权重" if back else "前向传播 · 计算预测", S * 0.5, S * 0.09, 24,
                hx("#ff8d70") if back else blue, 0.92)
        for l in range(2):
            for i, (x0, y0) in enumerate(layers[l]):
                for j, (x1, y1) in enumerate(layers[l + 1]):
                    w = 1 + 2.5 * ((i * 7 + j * 3 + int(tt / 2.6)) % 4) / 3
                    line(x0, y0, x1, y1, w, 0.30, gold if back else blue)
                    if not back and l == int(f * 2 - 1e-9):
                        ff = f * 2 - l
                        dot(mix(x0, x1, ff), mix(y0, y1, ff), 4.2, 0.95, blue)
                    if back and l == 1 - int(f * 2 - 1e-9):
                        ff = 1 - (f * 2 - (1 - l))
                        dot(mix(x0, x1, ff), mix(y0, y1, ff), 4.5, 0.98, hx("#ff785a"))
        for li, l in enumerate(layers):
            for x, y in l:
                dot(x, y, 10, 0.95, gold if li == 1 else col)
        for cx_, lab in ((S * 0.16, "输入层"), (S * 0.50, "隐藏层"), (S * 0.84, "输出层")):
            caption(lab, cx_, S * 0.89, 22, col, 0.82)

    elif kind == "xor":
        pts = [(0.3, 0.3, 1), (0.7, 0.7, 1), (0.3, 0.7, 0), (0.7, 0.3, 0)]
        ang = 0.5 + tt * 0.9
        c0 = (0.5 + 0.1 * math.sin(tt * 1.3), 0.5 + 0.1 * math.cos(tt * 1.1))
        dx, dy = math.cos(ang), math.sin(ang)
        span = S * .435
        cx, cy = c0[0]*S, c0[1]*S
        line(cx-span*dx, cy-span*dy, cx+span*dx, cy+span*dy, 3, .9, gold)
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
        caption("参数量 · 按面积比较", 235, 45, 28, gold)
        items = [("GPT-1", 0.117, "1.17 亿", 0.2, S * 0.02), ("GPT-2", 1.5, "15 亿", 0.8, S * 0.235), ("GPT-3", 175.0, "1750 亿", 1.4, S * 0.465)]
        base = S * 0.74
        set_font(ctx, SERIF, bold=True)
        for name, pc, lab, t0, x in items:
            k = float(smooth((tt - t0) / (1.0 if pc > 100 else 0.4)))
            if k <= 0:
                continue
            side = max(4.0, S * 0.52 * math.sqrt(pc / 175.0) * k)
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
        caption(d_["unit"], S/2, S*.14, 29)
        n = len(items)
        top, rowh = S * 0.25, min(S * 0.24, S * 0.61 / n)
        x0, wmax = S * 0.34, S * 0.46
        xr = x0 + wmax * d_["ref"][0] / vmax if d_.get("ref") else None
        for i, (lab, v, disp) in enumerate(items):
            k = float(smooth((tt - 0.2 - 0.5 * i) / 0.7))
            hi = i == n - 1
            y = top + i * rowh
            set_font(ctx, SERIF, bold=hi)
            ctx.set_font_size(28); ctx.set_source_rgba(r, g, b, 1.0 if hi else 0.7)
            e = ctx.text_extents(lab); ctx.move_to(x0 - 14 - e.x_advance, y + rowh * 0.5); ctx.show_text(lab)
            bw_ = max(3.0, wmax * v / vmax * k)
            ctx.set_source_rgba(*gold if hi else blue, 0.95 if hi else 0.58); ctx.rectangle(x0, y + rowh * 0.18, bw_, rowh * 0.46); ctx.fill()
            val_size = 34 if hi else 28
            ctx.set_font_size(val_size)
            ev = ctx.text_extents(disp)
            vx = x0 + bw_ + 12
            # Prevent value label from straddling the vertical reference dashed line
            if xr is not None and vx - 6 < xr < vx + ev.x_advance + 6:
                if bw_ >= ev.x_advance + 20:
                    ctx.set_source_rgba(*hx("#0b1520"), k)
                    ctx.move_to(x0 + bw_ - ev.x_advance - 10, y + rowh * 0.53)
                else:
                    ctx.set_source_rgba(r, g, b, k)
                    ctx.move_to(xr + 10, y + rowh * 0.53)
            else:
                ctx.set_source_rgba(r, g, b, k)
                ctx.move_to(vx, y + rowh * 0.53)
            ctx.show_text(disp)
        if d_.get("ref"):
            rv, rl = d_["ref"]
            assert xr is not None
            ctx.set_source_rgba(r, g, b, 0.7); ctx.set_line_width(2); ctx.set_dash([7, 6])
            ctx.move_to(xr, top - 6); ctx.line_to(xr, top + n * rowh + 6); ctx.stroke(); ctx.set_dash([])
            set_font(ctx, SERIF, bold=False); ctx.set_font_size(23)
            e = ctx.text_extents(rl); ctx.move_to(min(S - e.x_advance - 4, xr - e.x_advance / 2), top + n * rowh + 34); ctx.show_text(rl)

    elif kind == "elo":
        caption("训练趋势示意", 126, 50, 26, col, .8)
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
        ctx.set_source_rgba(r, g, b, 0.88); ctx.move_to(S * 0.04, S * 0.09); ctx.show_text("约100万碱基对 · 调控预测")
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
        ctx.set_source_rgba(r, g, b, 0.82); ctx.move_to(x0, S * 0.93); ctx.show_text("26项评估中25项追平或超过对照")

    elif kind == "humanoid":
        # Side-view articulated figure. The feet stay planted through compression,
        # then the centre follows a ballistic arc as the body tucks and extends.
        ground = 424
        flight = min(1., max(0., (tt-.87)/1.65))
        crouch = math.sin(math.pi*min(1., tt/.87)) if tt < .87 else math.sin(
            math.pi * min(1., max(0., (tt-2.52)/.95)))
        tuck = math.sin(math.pi*flight)**2
        x = 115+240*flight
        y = ground - 119 + 39*crouch - 4*flight*(1-flight)*165
        line(25, ground, 445, ground, 2, .48)
        for i in range(28):
            f = i/27
            dot(115+240*f, ground-119-660*f*(1-f), 2.2, .65 if f < flight else .18, gold)
        ctx.save()
        ctx.translate(x,y)
        ctx.rotate(-math.tau*(flight-.12*math.sin(math.tau*flight)))
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for side in (-1,1):
            foot = (side*19 - 47*tuck, 115-39*crouch-81*tuck)
            length = math.hypot(*foot)
            h = math.sqrt(max(0,60**2-(length/2)**2))
            knee = (foot[0]/2+h*foot[1]/length, foot[1]/2-h*foot[0]/length)
            tone = col if side > 0 else blue
            line(0,0,*knee,12,.94,tone)
            line(*knee,*foot,10,.9,tone)
            line(*foot,foot[0]+16,foot[1],8,1,tone)
            dot(*knee,5,.9,gold)
        ctx.rotate(.43*crouch+.33*tuck)
        line(0,0,0,-68,24,1)
        dot(0,-94,20)
        line(5,-96,18,-96,7,1,hx("#18313d"))
        for side in (-1,1):
            elbow = (side*(28+20*crouch), -23-50*tuck)
            hand = (elbow[0]+31, elbow[1]+29-54*tuck-32*crouch)
            line(0,-62,*elbow,10,1,blue)
            line(*elbow,*hand,9,1)
            dot(*hand,7,1,gold)
        ctx.restore()

    elif kind == "trillion_open":
        caption("模型发布与权重开放", 235, 56, 31)
        line(55,112,55,409,2,.45)
        for i, (day, name, detail) in enumerate((
            ("07.16", "Kimi K3", "2.8万亿总参数 · 服务上线"),
            ("08.12", "Qwen3.8", "2.4万亿总参数 · 开放权重"),
            ("08.13", "DeepSeek-V4-Pro", "正式版上线"),
        )):
            y = 137+120*i
            k = float(smooth((tt - .12 - .54*i) / .57))
            dot(55,y-10,8,k,gold)
            text(ctx, day, 85,y,29,gold,k)
            text(ctx, name, 185,y,30,col,k,bold=True)
            text(ctx, detail, 85,y+45,25,col,.8*k)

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
