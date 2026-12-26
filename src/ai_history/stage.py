"""Chapter copy and central demonstrations. Work in logical 1080p coordinates."""

from __future__ import annotations

import math
import re

import cairo

from .config import LATIN, SERIF, RenderSpec, hx, smooth
from .fonts import measure_advance
from .graphics import photo_surface, text
from .viz import VS, viz_draw


# Short reading cues for the corresponding animation, in the order it unfolds.
STEPS = {
    "workshop": ("提出问题", "交流方法", "研究方向"),
    "sort": ("排序示例", "比较交换", "有序输出"),
    "multimodal": ("不同输入", "整合信息", "理解问题"),
    "tools": ("选择资源", "协议连接", "调用工具"),
    "neuron": ("输入信号", "跨过阈值", "触发输出"),
    "vonneumann": ("存储指令", "读取指令", "执行运算"),
    "turing": ("隔开身份", "文字问答", "判断身份"),
    "tree": ("候选走法", "推演局面", "比较得分"),
    "perceptron": ("输入样本", "比较答案", "调整权重"),
    "chat": ("寻找关键词", "套用规则", "生成反问"),
    "xor": ("两组样本", "尝试直线", "无法分开"),
    "rules": ("订单需求", "匹配规则", "配置硬件"),
    "backprop": ("作出预测", "反传误差", "更新参数"),
    "selfplay": ("自我对弈", "预测胜率", "修正估计"),
    "lstm": ("写入", "保存状态", "读取"),
    "conv": ("手写数字", "提取特征", "识别数字"),
    "layers": ("高维数据", "压缩表示", "尝试还原"),
    "mosaic": ("收集图像", "人工标注", "核对类别"),
    "cnn": ("像素", "卷积特征", "类别得分"),
    "gan": ("合成样本", "判别真假", "对抗训练"),
    "resnet": ("堆叠网络层", "跨层连接", "残差相加"),
    "mcts": ("选择落点", "搜索后续", "评估胜率"),
    "code": ("定位错误", "修改运算符", "重跑测试"),
    "attention": ("词向量", "分配注意力", "汇总上下文"),
    "elo": ("自我对弈", "更新网络", "对局检验"),
    "cloze": ("遮住词语", "读取上下文", "填空"),
    "protein": ("氨基酸序列", "空间关系", "三维结构"),
    "diffusion": ("随机噪声", "模拟去噪", "图灵原照"),
    "video": ("文字描述", "连续画面", "镜头运动"),
    "voice": ("语音输入", "模型处理", "语音回应"),
    "computer": ("查看截图", "点击目标", "检查结果"),
    "robot": ("理解指令", "定位物品", "控制机械臂"),
    "world": ("描述场景", "输入动作", "更新视角"),
    "genome": ("序列输入", "模型预测", "调控信号"),
    "video_av": ("参考素材", "分镜生成", "音画同步"),
    "humanoid": ("起跳", "空中转体", "落地平衡"),
    "sandbox": ("受控环境", "行为观察", "人工复核"),
    "unitdist": ("平面点集", "连接等距点", "统计连线"),
    "ns": ("外力", "速度场", "流线示意"),
    "physics_sci": ("建立模型", "编写工具", "核对计算"),
    "yangmills": ("存在性问题", "形式化手稿", "独立核查"),
    "riemann": ("临界带", "临界线", "零点示例"),
    "bsd": ("椭圆曲线", "有理点", "秩猜想"),
}


def fit(ctx, s, x, y, size, width, color, a, *, align="left", bold=False):
    advance = measure_advance(ctx, s, SERIF, size, bold)
    size *= min(1, width / max(1, advance))
    return text(ctx, s, x, y, size, color, a, align=align, bold=bold)


def chapter(ctx, bt, life, a, cream, accent, wrap):
    """Left column. Never discard the last line of an archival note."""
    x, w = 65, 502
    subject, _, when = bt["title"].partition("· ")
    year = bt["year"]
    section = bt.get("cat") or (
        "研究低潮" if bt.get("setback") else "早期探索" if year < 1970
        else "学习与推理" if year < 2000 else "深度学习" if year < 2017 else "模型架构"
    )
    if not when or not re.search(r"\d{4}", when):
        subject = bt["title"]
        when = bt["date"][:7].replace("-", ".")
    if len(bt["date"]) >= 7 and len(when) == 4:
        when = bt["date"][:7].replace("-", ".")
    date = text(ctx, when, x, 108, 32, accent, a, font=LATIN, bold=True)
    xx = x + date.x_advance + 18
    ctx.set_source_rgba(*accent, .70*a)
    ctx.rectangle(xx, 95, 47 * float(smooth(life/.50)), 2)
    ctx.fill()
    text(ctx, section, xx + 65, 106, 25, accent, .86*a)
    fit(ctx, subject.strip(), x-2, 194, 55, w+8, cream, a, bold=True)
    cursor = 275
    for key, size, count, color, strength in (
        ("desc", 34, 14, cream, 1),
        ("first", 30, 16, accent, 1),
        ("story", 28, 17, cream, .78),
        ("fore", 26, 18, accent, .9),
    ):
        if not bt.get(key):
            continue
        for paragraph in bt[key].splitlines():
            for line in wrap(paragraph, count):
                fit(ctx, line.strip(), x, cursor, size, w, color, a*strength, bold=key=="first")
                cursor += size * 1.5
        cursor += 20
    # The source labels stay outside the curve so close dates never overprint one another.
    refs = bt.get("echo", ())
    if refs:
        cursor = max(cursor + 72, 958 - (len(refs)-1)*42)
        text(ctx, "相关节点", x, cursor-54, 23, accent, a*.72)
        for j, (date, name) in enumerate(refs):
            k = float(smooth((life - .2 - .10*j)/.35))*a
            text(ctx, str(int(date)), x, cursor, 25, accent, .86*k, font=LATIN)
            ctx.set_source_rgba(*accent, .42*k)
            ctx.rectangle(x+70, cursor-8, 36, 1.5)
            ctx.fill()
            fit(ctx, name, x+126, cursor, 24, w-126, cream, .82*k)
            cursor += 42


def archive(ctx, bt, spec, x, y, width, height, a):
    """Keep each still and its provenance together throughout the card."""
    sc = spec.scale
    photo = photo_surface(bt["image"], int(width*sc), int(height*sc),
                          mono=bt["year"] < 2012.7, cold=bool(bt.get("setback")))
    ctx.save()
    ctx.translate(x, y)
    ctx.scale(1/sc, 1/sc)
    ctx.set_source_surface(photo, -photo.get_width()/2, -photo.get_height()/2)
    ctx.paint_with_alpha(a)
    ctx.restore()
    caption = bt.get("photo_caption")
    if caption:
        y += (photo.get_height()/2-40)/sc+41
        fit(ctx, caption, x, y, 23, width+22, hx("#e6e0d1"), .85*a, align="center")


def demonstration(ctx, bt, spec, life, a, cream, accent, refs):
    """Use the centre of the composition for an evolving figure with reading cues."""
    portrait = spec.orient == "portrait"
    x, y = (811, 508) if portrait else (970, 248)
    kind = bt.get("viz")
    card = not (kind or bt.get("readout")) and bt.get("image")
    width = 432 if portrait else 676
    if card:
        archive(ctx, bt, spec, x, y, width, 360 if portrait else 400, a)
        return
    ctx.save()
    ctx.translate(x, y)
    # A light drafting grid gives the changing illustrations a stable scale.
    for i in range(-9, 10):
        for j in range(-5, 6):
            alpha = 1 - (i/10)**2 - (j/6)**2
            if alpha > 0:
                ctx.set_source_rgba(*accent, a*.28*alpha)
                ctx.rectangle(i*width/18, j*38, 2, 2)
                ctx.fill()
    if kind:
        size = 360 if portrait else 452
        # Native vector strokes; fade the whole diagram as a group on transitions only.
        ctx.save()
        ctx.translate(-size/2, -size/2)
        ctx.scale(size/VS, size/VS)
        # Keep moving lines and perspective grids out of the neighbouring columns.
        side = 38 if portrait else 105
        ctx.rectangle(-side, -8, VS+2*side, VS+16)
        ctx.clip()
        if a < .999:
            ctx.push_group()
        viz_draw(kind, ctx, min(1, life / (bt["close"] - bt["open"])), life, cream, refs=refs)
        if a < .999:
            ctx.pop_group_to_source()
            ctx.paint_with_alpha(a)
        ctx.restore()
        steps = STEPS.get(kind)
        if steps:
            step_size = 22 if portrait else 28
            max_sw = width * (0.24 if portrait else 0.28)
            for i, s in enumerate(steps):
                xx = (i-1)*width*.346
                k = float(smooth((life - i*.53)/.40))
                fit(ctx, s, xx, 263, step_size, max_sw, accent if k>.5 else cream,
                    a*(.52+.48*k), align="center")
                if i < 2:
                    px = xx + width*.173
                    ctx.set_line_width(1.6)
                    ctx.set_source_rgba(*accent, .57*a)
                    span = 8 if portrait else 20
                    ctx.move_to(px-span, 253)
                    ctx.line_to(px+span, 253)
                    ctx.stroke()
                    ctx.arc(px-span+2*span*float(smooth((life-.26-i*.53)/.66)), 253, 3.0 if portrait else 3.5, 0, math.tau)
                    ctx.set_source_rgba(*accent,a)
                    ctx.fill()
    elif bt.get("readout"):
        big, small = bt["readout"]
        fit(ctx, big, 0, 23+18*(1-float(smooth(life/.6))), 117, width, accent, a,
            align="center", bold=True)
        fit(ctx, small, 0, 105, 32, width, cream, a, align="center")
    ctx.restore()


def draw_chapter(ctx, bt, spec: RenderSpec, t, ov, cream, refs, wrap):
    life = t - bt["open"]
    a = float(smooth(life/.28) * (1-smooth((t-bt["close"]+.06)/.22))) * (1-ov)
    if a <= .005:
        return
    accent = hx("#9cceed" if bt.get("setback") else "#f8cd82")
    chapter(ctx, bt, life, a, cream, accent, wrap)
    demonstration(ctx, bt, spec, life, a, cream, accent, refs)
    if bt.get("image") and (bt.get("viz") or bt.get("readout")):
        if spec.orient == "portrait":
            archive(ctx, bt, spec, 815, 948, 390, 215, a)
        else:
            archive(ctx, bt, spec, 1659, 416, 415, 303, a)
