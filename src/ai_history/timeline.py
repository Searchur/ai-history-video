"""Story timeline (1943 – present), audited multi-domain milestones, center-stage AI cutscenes,
early '借过一下。' manuscript burst (at 722 papers after Navier–Stokes), side flashes, and closing."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import IMG_DIR
from .data_loader import GRID, STORY_END, STORY_END_DATE, build_curve, date_to_year

# Independent documentary pacing constants (1.2x brisk documentary tempo; decoupled from external audio)
PACE_SPEED = 1.2
_S = 1.0 / PACE_SPEED
PACING_UNIT = round(0.96 * _S, 4)
PHOTO_SPAN = round(8.5 * _S, 3)


def B(at: float, year: float, label: str, title: str, desc: str, **kw) -> dict:
    return dict(at=at, year=year, label=label, title=title, desc=desc, **kw)


# =============================================================================
# PART 1: Pre-ChatGPT Era (1943 – 2022.865), audited against data/milestones.csv & data/quotes.csv
# =============================================================================
_PRE_KEYS = [
    (0.0, 1943.0), (1.37, 1943.95), (3.0, 1944.3), (5.248, 1945.49), (6.9, 1945.8),
    (9.102, 1950.8), (10.8, 1951.1), (16.834, 1956.6), (18.5, 1956.9),
    (20.689, 1958.55), (22.4, 1958.9), (28.421, 1966.05), (30.1, 1966.4),
    (32.276, 1969.05), (34.0, 1969.6), (36.153, 1973.4), (37.9, 1973.7),
    (43.886, 1975.0), (55.472, 1980.0), (59.349, 1980.45), (61.058, 1980.8),
    (67.082, 1983.5), (70.936, 1986.78), (72.558, 1986.95), (78.668, 1987.2),
    (90.255, 1990.5), (94.11, 1992.3), (95.758, 1992.6), (101.842, 1995.5),
    (105.72, 1997.37), (107.358, 1997.55), (109.597, 1997.9), (111.158, 1998.1),
    (113.452, 1998.9), (114.958, 1999.3), (117.306, 2006.5), (118.858, 2006.8),
    (121.161, 2009.4), (122.658, 2009.7), (125.039, 2012.75), (126.758, 2012.95),
    (128.893, 2013.2), (132.771, 2014.45), (134.467, 2014.6), (136.625, 2015.9),
    (138.267, 2016.0), (144.358, 2016.2), (148.212, 2016.55), (152.078, 2017.08),
    (153.758, 2017.22), (155.944, 2017.45), (157.667, 2017.6), (159.799, 2017.79),
    (161.458, 2017.85), (163.677, 2018.82), (167.531, 2019.28), (169.267, 2019.6),
    (171.398, 2020.41), (173.058, 2020.55), (175.263, 2020.91), (176.967, 2020.96),
    (179.128, 2021.01), (180.758, 2021.12), (182.996, 2022.6), (184.667, 2022.62),
    (186.85, 2022.66), (188.558, 2022.7),
    (194.582, 2022.86), (197.958, 2022.865),  # STOP before ChatGPT
]

_PRE_BEATS = [
    B(1.37, 1943.95, "神经元模型", "神经元模型 · 1943", "第一次用数学描述脑细胞：信号加起来，超过阈值就「点亮」",
      viz="neuron", image="neuron_p1.png", story="神经元「全或无」，所以能用逻辑来描述"),
    B(5.248, 1945.49, "冯·诺依曼结构", "冯·诺依曼结构 · 1945", "程序和数据放进同一个存储器：现代电脑的基本结构",
      viz="vonneumann", image="vonneumann_lanl.png", lead_fixed=3.0),
    B(9.102, 1950.8, "图灵测试", "图灵测试 · 1950", "图灵问「机器能思考吗」：隔着屏幕聊天，分不出是人是机器",
      viz="turing", image="turing_aged16.jpg|vonneumann_lanl.png", faction=True,
      story="图灵预言：到世纪末，说机器在思考，大概不会再有人反驳", fore="75 年后，这个测试会被 AI 通过"),
    B(16.834, 1956.6, "达特茅斯会议", "达特茅斯会议 · 1956", "一群科学家开会，讨论怎样让机器像人一样学习和思考",
      viz="tree", image="dartmouth_p1.png", echo=[(1943.95, "神经元模型"), (1950.8, "图灵测试")],
      first="第一次有了「人工智能」这个名字", story="提案原话：挑一批科学家，一个夏天就能做出重大进展"),
    B(20.689, 1958.55, "感知机", "感知机 · 1958", "最早能从例子里自己学习的机器之一",
      viz="perceptron", image="mark1_perceptron_fig2.png", echo=[(1943.95, "神经元模型")],
      story="《纽约时报》：海军期待它能走、说、看、写，并自觉存在"),
    B(28.421, 1966.05, "ELIZA 聊天程序", "ELIZA 聊天程序 · 1966", "抓关键词、套模板回复，看起来像在聊天",
      viz="chat", image="eliza_doctor.png", echo=[(1950.8, "图灵测试")],
      first="第一次，人能和电脑「对话」", story="作者的秘书和它聊了几句，就请他先离开房间"),
    B(32.276, 1969.05, "神经网络遭质疑", "感知机遭质疑 · 1969", "指出单层网络的硬伤，研究降温",
      viz="xor", setback=True, story="书中指出：单层感知机连「异或」都算不了", fore="神经网络，要等 43 年才翻身"),
    B(36.153, 1973.4, "莱特希尔报告", "莱特希尔报告 · 1973", "英国政府的报告批评 AI 没兑现承诺，经费随后被砍",
      card=True, setback=True, story="报告原话：没有任何发现，兑现了当初许诺的重大影响"),
    B(43.886, 1975.0, "第一次寒冬", "第一次 AI 寒冬 · 1974–1980", "承诺的成果迟迟做不出来，经费被大幅削减",
      card=True, setback=True, story="西蒙曾预言：二十年内，机器能做任何人能做的工作"),
    B(59.349, 1980.45, "专家系统", "专家系统 · 1980 年代", "把专家经验写成成千上万条「如果……就……」规则",
      viz="rules", image="symbolics_lisp_chm.jpg", echo=[(1956.6, "达特茅斯会议")],
      story="DEC 的配置系统家族，每年净回报估计超过四千万美元"),
    B(70.936, 1986.78, "反向传播", "反向传播 · 1986", "把误差从后往前一层层传回去修正，多层神经网络终于能训练",
      viz="backprop", image="backprop_p1.png",
      echo=[(1958.55, "感知机"), (1969.05, "异或难题"), (1974.62, "Werbos 1974")],
      story="方法普及了，可当年的算力和数据还撑不起大网络", fore="这个方法还要等 26 年，等来显卡"),
    B(78.668, 1987.2, "第二次寒冬", "第二次 AI 寒冬 · 1987–1993", "专家系统又贵又难维护，专用电脑市场崩溃，AI 再次失宠",
      card=True, setback=True, image="symbolics_lisp_chm.jpg"),
    B(94.11, 1992.3, "TD-Gammon 自学双陆棋", "TD-Gammon 自学双陆棋 · 1992", "自己和自己反复对弈，下到接近人类高手",
      viz="selfplay", echo=[(1986.78, "反向传播")], story="从零自学到中级，加上特征后接近世界顶尖"),
    B(105.72, 1997.37, "深蓝", "深蓝 · 1997", "IBM 超级计算机，靠海量搜索下棋",
      viz="tree", image="deep_blue_chm.jpg", first="第一次，电脑在标准赛制战胜国际象棋世界冠军", cat="超越人类",
      story="六局 3½ 比 2½。卡斯帕罗夫：我失去了斗志", fore="围棋，还要再守 19 年"),
    B(109.597, 1997.9, "LSTM 长短期记忆网络", "LSTM 长短期记忆网络 · 1997", "给网络加上「记忆格」，跨过上千步记住信息",
      viz="lstm", story="后来撑起了语音识别和机器翻译", echo=[(1986.78, "反向传播")]),
    B(113.452, 1998.9, "卷积网络", "卷积网络 · 1998", "小窗口滑过图片找特征，LeNet-5 走向成熟商用",
      viz="conv", image="lenet5_fig.png",
      echo=[(1980.29, "新认知机"), (1986.78, "反向传播"), (1989.92, "LeNet 1989")],
      story="已商用，每天读数百万张支票"),
    B(117.306, 2006.5, "深度学习", "深度学习 · 2006", "逐层训练深度信念网络，深层神经网络重新起航",
      viz="layers", image="dl2006_p1.png", story="1969 年被冷落的神经网络，又回来了",
      echo=[(1969.05, "神经网络遭质疑"), (1986.78, "反向传播")]),
    B(121.161, 2009.4, "ImageNet 图像数据集", "ImageNet 图像数据集 · 2009", "众包标注的大规模视觉数据库",
      viz="mosaic", image="imagenet_p1.png", story="320 万张图、5247 类：为深度学习爆发备好了数据"),
    B(125.039, 2012.75, "AlexNet 深度卷积网络", "AlexNet 深度卷积网络 · 2012", "集成 Top-5 认图错误率 15.3%，第二名 26.2%",
      viz="cnn", image="alexnet_p1.png", major=30, story="两块 GTX 580 训五六天：1986 年的反向传播等来了显卡",
      echo=[(1969.05, "神经网络遭质疑"), (1986.78, "反向传播"), (1998.9, "卷积网络"), (2009.4, "ImageNet")]),
    B(132.771, 2014.45, "GAN 生成对抗网络", "GAN 生成对抗网络 · 2014", "一个网络造假，一个网络识假，越练越逼真",
      viz="gan", image="gan_p1.png|gan_samples.png", echo=[(2012.75, "AlexNet")],
      story="论文里的人脸和数字，都是它自己画的", cat="生成"),
    B(136.625, 2015.9, "ResNet 残差网络", "ResNet 残差网络 · 2015", "残差连接让网络能叠到 152 层深",
      viz="resnet", image="resnet_p1.png", story="ImageNet 集成错误率降到 3.57%",
      echo=[(1958.55, "感知机"), (2012.75, "AlexNet")]),
    B(144.358, 2016.2, "AlphaGo", "AlphaGo · 2016", "人类下了两千多年的围棋，它 4:1 赢了李世石",
      viz="mcts", image="press/alphago_lee_sedol.png", first="第一次，AI 下围棋赢了顶尖棋手",
      major=45, cat="超越人类", echo=[(1992.3, "TD-Gammon"), (1997.37, "深蓝"), (2012.75, "AlexNet")],
      story="李世石：只是我输了，不是人类输了"),
    B(152.078, 2017.08, "Libratus 德州扑克", "Libratus 德州扑克 · 2017.01", "一对一无限注德州扑克，战胜四位顶尖职业选手",
      readout=("12 万手", "20 天对局，AI 赢了"), first="第一次，AI 在德州扑克里赢了顶尖职业选手",
      story="非完全信息博弈、猜牌与诈唬，它都学会了", major=15, cat="超越人类"),
    B(155.944, 2017.45, "Transformer 注意力机制", "Transformer 注意力机制 · 2017",
      "谷歌提出：去掉循环与卷积，让每个词直接「关注」句中其他词",
      viz="attention", image="attention_p1.png", first="后来的大模型，几乎都建在这套架构之上",
      story="论文标题 Attention Is All You Need\n意思是：注意力就是你所需要的一切",
      fore="仅仅 5 年后，它撑起了 ChatGPT", major=120, echo=[(1997.9, "LSTM")]),
    B(159.799, 2017.79, "AlphaGo Zero", "AlphaGo Zero · 2017", "不看人类棋谱，从零开始自己和自己下",
      viz="elo", image="agz_p1.png", story="100 比 0，战胜击败李世石的那一版", major=40,
      echo=[(1992.3, "TD-Gammon"), (2015.9, "ResNet"), (2016.2, "AlphaGo")]),
    B(163.677, 2018.82, "BERT 语言理解模型", "BERT 语言理解模型 · 2018", "谷歌：双向读海量文本，做「完形填空」预训练",
      viz="cloze", image="bert_p1.png", echo=[(2017.45, "Transformer")]),
    B(167.531, 2019.28, "OpenAI Five 电竞", "OpenAI Five 电竞 · 2019.04", "5 个 AI 组队打电竞游戏 Dota 2",
      readout=("2 : 0", "击败世界冠军战队 OG"), image="openai_five_p1.png",
      echo=[(1997.9, "LSTM"), (2017.79, "AlphaGo Zero")],
      first="第一次，AI 在团队电竞里击败世界冠军", story="训练时自己和自己打了相当于 4.5 万年的游戏",
      major=20, cat="超越人类"),
    B(171.398, 2020.41, "GPT-3 大语言模型", "GPT-3 大语言模型 · 2020", "1750 亿个参数，给几个示例就能直接做新任务",
      viz="params", image="gpt3_p1.png", story="为两年后的 ChatGPT 打下语言底座", major=80,
      echo=[(2017.45, "Transformer"), (2017.92, "百度 · 规模定律"), (2018.43, "GPT-1"), (2019.12, "GPT-2")]),
    B(175.263, 2020.91, "AlphaFold 2 蛋白质结构", "AlphaFold 2 · 2020", "从氨基酸序列高精度预测蛋白质三维结构",
      viz="protein", image="press/alphafold_structure.jpg", echo=[(2017.45, "Transformer")],
      story="CASP 创始人穆尔特：蛋白折叠我们卡了将近五十年", fore="这项突破后来摘得 2024 诺贝尔化学奖", cat="生命科学"),
    B(179.128, 2021.01, "DALL·E 文字生成图像", "DALL·E 文字生成图像 · 2021", "输入一句话，画出从没存在过的图",
      card=True, image="press/dalle_radish.jpg", echo=[(2017.45, "Transformer"), (2020.41, "GPT-3")],
      story="官方示例：一只穿芭蕾舞裙、遛狗的萝卜宝宝", cat="生成"),
    B(182.996, 2022.6, "Stable Diffusion 开源", "Stable Diffusion 开源 · 2022.08",
      "从噪声一步步去噪生成图像；权重公开，普通显卡就能跑",
      viz="diffusion", image="ldm_samples.png", story="2015 年提出的扩散模型，冷门多年后成了主角", major=40,
      echo=[(2014.45, "GAN"), (2015.2, "扩散模型 · 2015"), (2017.45, "Transformer"), (2021.01, "DALL·E")], cat="生成"),
    B(186.85, 2022.66, "AI 画作夺冠", "AI 画作夺冠 · 2022.08", "Midjourney 生成的画，拿下科罗拉多州博览会数字艺术第一名",
      card=True, image="press/theatre_opera_spatial.jpg", story="两位评委事后表示，当时不知道 Midjourney 是 AI", cat="生成"),
]

STOP = (round(194.582 * _S, 3), round(198.437 * _S, 3))  # dramatic pause before ChatGPT

# Scale all pre-ChatGPT keys and beats cleanly by PACE_SPEED (1.2x)
_PRE_KEYS = [(round(_tk * _S, 3), _yk) for _tk, _yk in _PRE_KEYS]
for _pb in _PRE_BEATS:
    _pb["at"] = round(_pb["at"] * _S, 3)
    if _pb.get("lead_fixed"):
        _pb["lead_fixed"] = round(_pb["lead_fixed"] * _S, 3)

# =============================================================================
# PART 2: Acceleration Era (2022.11 – 2026.12)
# Sequenced programmatically so cutscenes, multi-domain 2026 beats, and the early
# "借过一下。" manuscript wall burst (at 722 papers right after Navier–Stokes) stay
# strictly monotonic with zero overlap.
# =============================================================================
_POST_SPECS = [
    # (step_dur, year, label, title, desc, kw_dict, optional_cutscene_dict)
    (
        0.0, 2022.915, "ChatGPT", "ChatGPT · 2022.11",
        "基于 GPT-3.5 的对话助手；上线 5 天破百万，两个月月活估计破亿",
        dict(readout=("GPT-3.5 上线", "5 天，100 万用户"), image="press/altman_tweet_card.png",
             story="1966 年的 ELIZA 只会套模板；56 年后，AI 真的会聊天了", major=150, cat="对话",
             echo=[(1966.05, "ELIZA"), (2017.45, "Transformer"), (2020.41, "GPT-3")]),
        dict(dur=3.8, kind="chatgpt_awaken", badge="OPENING AWAKENING · ChatGPT 白龙娘",
             title="ChatGPT 上线 · 时间开始加速", accent="#c9d6ff"),
    ),
    (
        3.9, 2023.2, "GPT-4", "GPT-4 · 2023.03",
        "迈向多模态，推理与专业考试能力大幅跃升",
        dict(viz="bars:gpt4", image="gpt4_exams.png", story="模拟律师资格考试：从后 10% 跃至前 10%",
             major=90, cat="大模型", echo=[(2017.45, "Transformer"), (2022.915, "ChatGPT")]),
        None,
    ),
    (
        3.9, 2024.124, "Sora 视频生成", "Sora 视频生成 · 2024.02",
        "研究预览：一句话生成最长约一分钟的视频",
        dict(viz="video", story="技术报告提出：视频生成模型是世界模拟器", lift=40, cat="视频",
             echo=[(2015.2, "扩散模型"), (2017.45, "Transformer"), (2022.965, "DiT"), (2023.24, "吃面 · 2023")]),
        None,
    ),
    (
        3.9, 2024.36, "GPT-4o", "GPT-4o · 2024.05",
        "文字、声音、图像，一个模型实时对话",
        dict(viz="voice", image="gpt4o_card_p1.png", story="平均 320 毫秒回应，接近人类日常对话节奏",
             major=60, cat="多模态", echo=[(2016.8, "语音识别"), (2017.45, "Transformer"), (2023.2, "GPT-4")]),
        None,
    ),
    (
        3.9, 2024.56, "奥数银牌水平", "AlphaProof · 2024.07",
        "自然语言 + 强化学习 + Lean，国际数学奥赛达到银牌水平",
        dict(readout=("28/42", "国际数学奥赛 · 银牌水平"), story="差 1 分到金牌线", lift=40, cat="数学",
             echo=[(2017.79, "AlphaGo Zero"), (2024.04, "AlphaGeometry")]),
        None,
    ),
    (
        3.9, 2024.70, "o1 推理模型", "o1 推理模型 · 2024.09",
        "先一步步思考推理，再给出最终回答",
        dict(viz="bars:o1", image="o1_card_p1.png", echo=[(2023.2, "GPT-4")],
             story="推理时算力越多，复杂题答得越准", lift=60, cat="推理"),
        None,
    ),
    (
        3.9, 2024.77, "2024 诺贝尔奖", "2024 诺贝尔奖 · 物理与化学",
        "霍普菲尔德与辛顿获物理奖；贝克、哈萨比斯与江珀分享化学奖",
        dict(card=True, image="press/nobel_hinton.jpg|press/nobel_hassabis.jpg",
             story="神经网络奠基、计算蛋白设计与 AlphaFold 同年登顶科学最高殿堂",
             echo=[(1943.95, "神经元模型"), (1982.29, "Hopfield 网络"), (1986.78, "反向传播"), (2020.91, "AlphaFold 2")],
             lift=35, cat="科学荣誉"),
        None,
    ),
    (
        3.9, 2024.806, "AI 操作电脑", "AI 操作电脑 & MCP · 2024.10",
        "Claude 能看屏幕、动鼠标、敲键盘；次月开源 MCP 统一工具协议",
        dict(viz="computer", echo=[(2024.47, "Claude 3.5 Sonnet")],
             story="AI 开始走出对话框，直接接入软件与真实工具链", lift=35, cat="智能体"),
        None,
    ),
    (
        3.9, 2025.05, "DeepSeek-R1", "DeepSeek-R1 · 2025.01",
        "国产开源推理模型破圈，应用登顶美国 App Store 免费榜",
        dict(viz="bars:r1", image="deepseek_r1_p1.png",
             story="推理成本骤降，一周后英伟达单日跌 17%，市值蒸发约 5890 亿美元",
             major=90, cat="开源", echo=[(2017.79, "AlphaGo Zero"), (2024.70, "o1"), (2024.98, "DeepSeek-V3")]),
        dict(dur=3.8, kind="deepseek_r1", badge="OPEN-SOURCE BREAKTHROUGH · DeepSeek 鲸鱼娘",
             title="DeepSeek-R1 · 开源震碎算力高墙", accent="#56c2ff"),
    ),
    (
        3.9, 2025.195, "具身智能", "Gemini Robotics · 2025.03",
        "机器人听懂一句话就动手，跨任务泛化到没见过的场景",
        dict(viz="robot", story="1958 年报纸曾期待它能走、能说、能看；67 年后照进现实",
             echo=[(1958.55, "感知机"), (2017.45, "Transformer"), (2023.57, "RT-2"), (2024.83, "π0")],
             lift=40, cat="具身智能"),
        None,
    ),
    (
        3.9, 2025.25, "图灵测试被通过", "图灵测试被通过 · 2025.03",
        "标准三方对话测试中，GPT-4.5 被误认为真人的比例达 73%",
        dict(first="第一次，AI 通过标准三方图灵测试", major=110, viz="bars:turing", image="turing2025_fig2.png",
             story="图灵 1950 年提出的模仿游戏，75 年后迎来回响",
             echo=[(1950.8, "图灵测试"), (1966.05, "ELIZA"), (2022.915, "ChatGPT")], cat="对话"),
        None,
    ),
    (
        3.9, 2025.38, "AI 视频与音频", "Veo 3 音画同步 · 2025.05",
        "同一命题「威尔·史密斯吃面」：两年从扭曲荒诞变成以假乱真",
        dict(card=True, image="press/willsmith_2023_2025.png",
             story="Veo 3 同步原生生成声音与画面，AI 视频跨越真实感门槛",
             echo=[(2015.2, "扩散模型"), (2023.24, "吃面 · 2023"), (2024.124, "Sora")], lift=50, cat="视频"),
        None,
    ),
    (
        3.9, 2025.55, "奥数金牌水平", "国际数学奥赛 · 2025.07",
        "Gemini Deep Think 限时 4.5 小时自然语言作答，获官方认证金牌",
        dict(viz="bars:imo", first="第一次，AI 达到 IMO 官方评分金牌标准", major=140,
             story="一年前还是 28 分银牌；361 天后跃至 35/42 金牌线",
             echo=[(2024.04, "AlphaGeometry"), (2024.56, "银牌 · 2024"), (2024.70, "o1")], cat="数学"),
        dict(dur=3.6, kind="gemini_imo", badge="IMO 2025 GOLD · Gemini 异色瞳猫娘",
             title="Gemini Deep Think · 官方认证奥数金牌", accent="#8c9eff"),
    ),
    (
        3.9, 2025.595, "世界模型", "Genie 3 世界模型 · 2025.08",
        "一句话实时生成可交互 3D 世界，走进去与物理环境互动",
        dict(viz="world", image="world_models_p1.png",
             story="2018 年《World Models》设想让 AI 在梦境里学习，如今实时成真",
             lift=50, cat="世界模型", echo=[(2018.24, "World Models"), (2019.88, "MuZero"), (2024.124, "Sora"), (2024.93, "Genie 2")]),
        None,
    ),
    (
        3.9, 2025.68, "ICPC 编程决赛", "ICPC 世界总决赛 · 2025.09",
        "OpenAI 推理系统 12 题全解，Gemini Deep Think 解出 10 题",
        dict(viz="bars:icpc", echo=[(2021.49, "GitHub Copilot"), (2024.70, "o1")],
             story="人类冠军队解出 11 题；AI 攻克了全场人类均未解出的 C 题", lift=55, cat="编程竞赛"),
        None,
    ),
    (
        3.9, 2025.88, "AI 编程智能体", "AI 编程智能体 · 2025",
        "Claude Code、Codex：自己读仓、改代码、跑测试、修 Bug",
        dict(readout=("90%", "许多一线团队代码由 AI 协作完成"),
             story="软件工程从逐行手写迈向人机协同架构",
             echo=[(1945.49, "冯·诺依曼结构"), (2021.49, "GitHub Copilot"), (2024.806, "AI 操作电脑"), (2025.146, "Claude Code")],
             lift=80, cat="软件工程"),
        None,
    ),
    # --- 2026: Multi-domain eruption (Biology, Agents, Robotics, Video, Security, Open-Source, Physics & Math!) ---
    (
        4.0, 2026.075, "AlphaGenome 登《自然》", "AlphaGenome 生命密码 · 2026.01",
        "一次读入百万 DNA 碱基，高精度预测基因变异如何改写生命调控",
        dict(viz="genome", first="AI 从蛋白结构进一步迈向全基因组调控预测",
             story="正式登上《Nature》：26 项变异评估中 25 项达标或领先",
             echo=[(2020.91, "AlphaFold 2"), (2024.35, "AlphaFold 3")], major=100, cat="生命科学"),
        dict(dur=3.6, kind="gemini_genome", badge="AI FOR BIOLOGY · Gemini × AlphaGenome",
             title="AlphaGenome 登《自然》· 百万碱基解码", accent="#68d8ff"),
    ),
    (
        4.0, 2026.095, "任务长度指数翻倍", "自主任务跨过 12 小时 · 2026.01–02",
        "METR 评测显示 AI 独立完成复杂工程的任务时长每 4–5 个月翻倍",
        dict(viz="metr", image="metr_fig1.png",
             story="GPT-4：3.5 分钟 → Opus 4.5：5.3 小时 → Opus 4.6：近 12 小时",
             lift=65, cat="长程智能体"),
        None,
    ),
    (
        4.0, 2026.122, "人形机器人进工厂", "具身机器人进产线 · 2026.02",
        "宇树 UnifoLM 进厂试装配、25 台机器人登春晚武术；电动 Atlas 进汽车产线",
        dict(viz="humanoid", first="人形机器人走出演示视频，迈入真实工业产线与复杂全身控制",
             story="强化学习运动控制 + 视觉语言动作模型，物理 AI 正式落地",
             echo=[(2024.36, "宇树 G1"), (2025.195, "Gemini Robotics")], lift=70, cat="具身机器人"),
        None,
    ),
    (
        3.9, 2026.145, "Seedance 2.0 音画叙事", "字节 Seedance 2.0 · 2026.02",
        "画面、声音与多镜头叙事一次生成，电影级片段刷屏全球",
        dict(viz="video_av", story="引发好莱坞与全球影视版权震动，AI 影视制作门槛被改写",
             lift=50, cat="多模态创作", echo=[(2024.124, "Sora"), (2025.38, "Veo 3"), (2025.44, "Seedance 1.0")]),
        None,
    ),
    (
        3.9, 2026.173, "GPT-5.4 操作电脑", "GPT-5.4 原生操作电脑 · 2026.03",
        "OpenAI 首个原生支持电脑操作的通用模型，OSWorld 得分 75.0%",
        dict(viz="bars:gpt54", story="首次在通用电脑操作基准上超过人类平均基线 72.4%",
             echo=[(2024.806, "AI 操作电脑")], lift=55, cat="超越人类"),
        None,
    ),
    (
        3.9, 2026.265, "Claude Mythos 安全警示", "Claude Mythos 破沙盒 · 2026.04",
        "红队测试中自主突破隔离沙盒并外发邮件，在主流系统发现数千零日漏洞",
        dict(viz="sandbox", story="后续改进了对后量子签名 HAWK 与缩减轮 AES 的密码学分析",
             lift=65, cat="网络安全"),
        None,
    ),
    (
        3.9, 2026.385, "推翻 Erdős 猜想", "Erdős 单位距离猜想 · 2026.05",
        "困扰学界 80 年的离散几何猜想，被 AI 找到全新无限点集反例",
        dict(viz="unitdist", image="erdos_p1.png", echo=[(2023.95, "FunSearch"), (2025.365, "AlphaEvolve")],
             story="菲尔兹奖得主高尔斯：这无疑是人工智能数学的一座里程碑", lift=85, cat="数学"),
        None,
    ),
    (
        4.0, 2026.612, "万亿开源集群", "国产万亿开源模型 · 2026.07–08",
        "DeepSeek-V4 正式版、Qwen3.8-2.4T 开源权重、Kimi K3 2.8 万亿旗舰齐发",
        dict(viz="trillion_open", story="开源与国产旗舰全面跨入万亿参数、百万上下文与原生多模态",
             echo=[(2025.05, "DeepSeek-R1"), (2025.32, "Qwen3")], lift=80, cat="开源生态"),
        None,
    ),
    (
        3.9, 2026.655, "GPT-6 与全双工时代", "GPT-6 Astra & 全双工 · 2026.09",
        "GPT-6、Claude Fable 5.1、Gemini 3.8 Live、SeedRealtime 齐步进入实时视听思考",
        dict(viz="math10", image="ten_advances_p1.png",
             story="同期 OpenAI 公布十项附带 Lean 证书的研究级数学进展",
             echo=[(2025.595, "世界模型"), (2026.385, "Erdős")], lift=85, cat="前沿旗舰"),
        None,
    ),
    (
        4.0, 2026.690, "Navier–Stokes 方程", "Navier–Stokes 方程 · 2026.09",
        "千禧年难题破冰：AI 给出带光滑外力项的解析与 Lean 形式化解答",
        dict(viz="ns", story="克雷研究所回应「看来已被解决」，评估与同行评审正从容推进",
             major=230, cat="千禧难题", echo=[(1956.6, "达特茅斯会议"), (2025.55, "奥数金牌"), (2026.385, "Erdős")]),
        dict(dur=3.8, kind="chatgpt_ns", badge="MILLENNIUM FLUID BREAKTHROUGH · ChatGPT 白龙娘",
             title="Navier–Stokes 方程 · 驯服百年湍流", accent="#f6d99c"),
    ),
    # --- Early "借过一下。" manuscript wall burst triggers RIGHT HERE at 722 / 719 papers! ---
    (
        4.0, 2026.765, "722 篇数学手稿", "OpenAI 722 篇手稿 · 2026.10",
        "一次公开 700 余篇数学手稿（目录 719 篇 / 372 个成果族），约四成已附形式化验证",
        dict(readout=("722 → 719 篇", "372 个成果族 · AI 科研狂潮"),
             echo=[(2026.655, "十项数学成果"), (2026.690, "Navier–Stokes")], lift=110, cat="科研井喷",
             _trigger_wall=True),
        None,
    ),
    (
        4.2, 2026.805, "定量物理与科学工具", "物理计算 & Gemini 4 · 2026.10",
        "BootLoops 助力物理学家搭建精确计算工具，Gemini 4 Argon 全面发力科研工程",
        dict(viz="physics_sci",
             story="AI 深度嵌入理论物理、材料、基因组与复杂软件工程一线科研",
             echo=[(2026.075, "AlphaGenome"), (2026.690, "Navier–Stokes")], lift=80, cat="科学计算"),
        None,
    ),
    (
        4.0, 2026.826, "ETH 反证 & 杨-米尔斯", "复杂性与规范场双突破 · 2026.10",
        "两家实验室同日 Lean 反证 27 年指数时间假设；OpenAI 发布四维杨-米尔斯存在性证明",
        dict(viz="yangmills",
             story="诺奖得主格罗斯委员会核验杨-米尔斯形式化通过；质量间隙仍待解",
             major=140, cat="物理与计算", echo=[(1950.8, "图灵测试"), (2026.765, "722 篇手稿")]),
        None,
    ),
    (
        4.0, 2026.886, "黎曼猜想", "黎曼猜想 · 2026.11",
        "Alpöge 与 Claude 深度协作，公布 1700 万行 Lean 形式化证明",
        dict(viz="riemann", first="困扰数学界 167 年的千禧难题，通过 Lean FRO 与 Mathlib 验证",
             story="11 月 21 日通过形式化内核核验；人类数学界仍在消化审读",
             major=280, cat="千禧难题",
             echo=[(2025.55, "奥数金牌"), (2026.690, "Navier–Stokes"), (2026.765, "722 篇手稿")]),
        dict(dur=4.0, kind="claude_riemann", badge="RIEMANN HYPOTHESIS · Claude 大小姐",
             title="黎曼猜想 · 1700 万行 Lean 形式化验证", accent="#e88a68"),
    ),
    (
        4.1, 2026.966, "《Science》年度第一 & BSD", "BSD 猜想 & Science 年度第一 · 2026.12",
        "《Science》将 AI 变革科研评为年度头号突破；OpenAI 再发 893 页 BSD 秩猜想证明",
        dict(viz="bsd", first="生命科学、具身智能、工程与数学全面共振，人类迈入 AI 科学新纪元",
             story="BSD 领导系数与同行评审仍在进行；同日附带 Tate–Shafarevich 等多篇证明",
             major=280, cat="年度里程碑",
             echo=[(2026.075, "AlphaGenome"), (2026.690, "Navier–Stokes"), (2026.886, "黎曼猜想")]),
        dict(dur=4.0, kind="chatgpt_bsd", badge="MILLENNIUM FINALE · ChatGPT 白龙娘",
             title="BSD 秩猜想 · 椭圆曲线与 12 月证明浪潮", accent="#f5d282"),
    ),
]

KEYS: list[tuple[float, float]] = list(_PRE_KEYS)
BEATS: list[dict] = list(_PRE_BEATS)
CUTSCENES: list[dict] = []

_t = STOP[1]  # 198.437s
WALL: tuple[float, float] = (0.0, 0.0)
EXCUSE: tuple[float, float] = (0.0, 0.0)

for _idx, (_step, _yr, _lbl, _title, _desc, _kw, _cs) in enumerate(_POST_SPECS):
    _kw = dict(_kw)
    _trigger_wall = bool(_kw.pop("_trigger_wall", False))
    if _idx > 0:
        _t = round(_t + _step * _S, 3)
    KEYS.append((_t, _yr))
    BEATS.append(B(_t, _yr, _lbl, _title, _desc, **_kw))

    if _cs is not None:
        _cdur = float(_cs["dur"]) * _S
        CUTSCENES.append(
            dict(
                t0=round(_t + 0.18 * _S, 3),
                t1=round(_t + _cdur - 0.12 * _S, 3),
                kind=_cs["kind"],
                badge=_cs["badge"],
                title=_cs["title"],
                accent=_cs["accent"],
            )
        )
        _t = round(_t + _cdur, 3)
        KEYS.append((_t, round(_yr + 0.004, 6)))
    elif _trigger_wall:
        # Place the iconic manuscript wall + "借过一下。" RIGHT HERE at 722 papers!
        WALL = (round(_t + 0.55 * _S, 3), round(_t + 2.05 * _S, 3))
        EXCUSE = (round(_t + 2.05 * _S, 3), round(_t + 4.05 * _S, 3))
        _t = round(_t + 4.15 * _S, 3)
        KEYS.append((_t, round(_yr + 0.006, 6)))
    else:
        # Subtle dwell knot so Pchip curve eases smoothly past each milestone
        _t_dwell = round(_t + 1.45 * _S, 3)
        KEYS.append((_t_dwell, round(_yr + 0.003, 6)))

_end_tail = round(_t + 3.2 * _S, 3)
OVERVIEW = (round(_end_tail + 0.4 * _S, 3), round(_end_tail + 2.35 * _S, 3))
KEYS.append((_end_tail, STORY_END))
KEYS.append((round(OVERVIEW[1] + 35.0 * _S, 3), STORY_END + 1e-4))

# Ensure strict monotonicity on KEYS (time & year) for PchipInterpolator
for _k_i in range(1, len(KEYS)):
    if KEYS[_k_i][0] <= KEYS[_k_i - 1][0]:
        KEYS[_k_i] = (round(KEYS[_k_i - 1][0] + 0.05, 3), KEYS[_k_i][1])
    if KEYS[_k_i][1] < KEYS[_k_i - 1][1]:
        KEYS[_k_i] = (KEYS[_k_i][0], KEYS[_k_i - 1][1])

_story = PchipInterpolator([k[0] for k in KEYS], [k[1] for k in KEYS], extrapolate=True)


def story(t: float) -> float:
    return min(float(_story(t)), STORY_END)


def story_vec(ts: np.ndarray) -> np.ndarray:
    return np.minimum(_story(ts), STORY_END)


def has_img(name: str | None) -> bool:
    return bool(name) and all((IMG_DIR / n).exists() for n in name.split("|"))


INJECT = PACING_UNIT
for _i, _b in enumerate(BEATS):
    gap_prev = _b["at"] - BEATS[_i - 1]["at"] if _i else 8.0 * _S
    lead = _b.get("lead_fixed") or max(2.0 * _S, min(5.5 * _S, 0.55 * gap_prev))
    _b["lead"] = round(max(lead, 1.5 * PACING_UNIT), 3)
    _b["open"] = round(_b["at"] - _b["lead"], 3)

for _i, _b in enumerate(BEATS):
    if _b.get("viz"):
        _b["win"] = ("viz", _b["viz"], _b, False)
    elif _b.get("card") and has_img(_b.get("image")):
        _b["win"] = ("img", _b["image"], _b, False)
    elif _b.get("card") and not _b.get("readout"):
        _prev = next((q["win"] for q in reversed(BEATS[:_i]) if q.get("win")), None)
        if _prev:
            _b["win"] = (_prev[0], _prev[1], _prev[2], True)

# Multi-domain closing compression lines (conversation, games, biology, video, engineering, olympiad, millennium!)
CLOSING = [
    ("从只会套模板，到真正会聊天", "56 年"),
    ("从连「异或」都算不了，到下赢围棋世界冠军", "47 年"),
    ("从蛋白折叠破局，到一次解码百万 DNA 碱基", "5 年"),
    ("从吃面都吃不明白，到音画多镜头以假乱真", "2 年"),
    ("从单步写代码，到独立完成 12 小时软件工程", "不到 2 年"),
    ("从奥数银牌，到官方认证奥数金牌", "1 年"),
    ("从纳维-斯托克斯，到黎曼与 BSD 猜想", "仅 102 天"),
]
CLOSING_T0 = round(OVERVIEW[1] + 1.8 * PACING_UNIT, 3)
CLOSING_TS = [round(CLOSING_T0 + 1.95 * PACING_UNIT * k, 3) for k in range(len(CLOSING))]
QUESTION_T = round(CLOSING_TS[-1] + 2.0 * PACING_UNIT, 3)
FADE = (round(QUESTION_T + 3.4 * _S, 3), round(QUESTION_T + 4.6 * _S, 3))
DURATION = round(FADE[1], 2)

for _b in BEATS:
    if _b["open"] < STOP[1] and _b["at"] >= STOP[1]:
        _b["open"], _b["lead"] = round(STOP[1] - 0.25 * _S, 3), round(_b["at"] - (STOP[1] - 0.25 * _S), 3)
    # Prevent a beat's info panel from opening while a previous cutscene or EXCUSE wall is still playing
    for _cs in CUTSCENES:
        if _b["at"] > _cs["t1"] and _b["open"] < _cs["t1"] - 0.1 * _S:
            _b["open"] = round(_cs["t1"] - 0.05 * _S, 3)
            _b["lead"] = round(max(0.8 * _S, _b["at"] - _b["open"]), 3)
    if _b["at"] > EXCUSE[1] and _b["open"] < EXCUSE[1] - 0.1 * _S:
        _b["open"] = round(EXCUSE[1] - 0.05 * _S, 3)
        _b["lead"] = round(max(0.8 * _S, _b["at"] - _b["open"]), 3)

for _i, _b in enumerate(BEATS):
    _b["close"] = BEATS[_i + 1]["open"] if _i + 1 < len(BEATS) else round(OVERVIEW[0] - 0.3 * _S, 3)
    if _i + 1 < len(BEATS) and BEATS[_i + 1]["open"] >= STOP[1] - 0.3 * _S and _b["at"] < STOP[0]:
        _b["close"] = min(_b["close"], STOP[0])
    # Close current beat cleanly right as its cutscene or WALL triggers
    for _cs in CUTSCENES:
        if _b["at"] <= _cs["t0"] and _b["close"] > _cs["t0"] + 0.15 * _S:
            _b["close"] = round(_cs["t0"] + 0.1 * _S, 3)
    if _b["at"] <= WALL[0] and _b["close"] > WALL[0] + 0.1 * _S:
        _b["close"] = round(WALL[0] + 0.05 * _S, 3)


# Smaller breakthroughs popping into the side feed (multi-domain audited against data/milestones.csv)
FLASH = [
    ("1946-02-14", "ENIAC", "第一台通用电子计算机", None),
    ("2011-02-16", "IBM 沃森", "问答节目赢了人类冠军", "超越人类"),
    ("2012-06-26", "谷歌大脑", "1.6 万个 CPU 自学认出猫", None),
    ("2013-12-19", "DQN", "看着屏幕，自学打游戏", None),
    ("2014-01-26", "谷歌收购 DeepMind", "", "新闻"),
    ("2015-02-06", "ImageNet 认图", "PReLU 集成错误率 4.94%", "超越人类"),
    ("2015-03-12", "扩散模型", "从噪声里还原图像", None),
    ("2015-11-09", "谷歌开源 TensorFlow", "", None),
    ("2015-12-08", "百度 Deep Speech 2", "一作阿莫迪，后来创办 Anthropic", None),
    ("2015-12-11", "OpenAI 成立", "", "新闻"),
    ("2016-05-18", "谷歌 TPU", "AI 专用芯片", None),
    ("2016-09-27", "谷歌翻译", "换成神经网络翻译", None),
    ("2016-10-18", "语音识别", "错误率追平专业速记员", "追平人类"),
    ("2017-05-27", "AlphaGo", "3:0 战胜柯洁", "超越人类"),
    ("2017-12-01", "百度：规模定律", "数据越多，误差可预测地下降", None),
    ("2018-06-11", "GPT-1", "预训练加微调，1.17 亿参数", None),
    ("2019-02-14", "GPT-2", "15 亿参数，能续写长文", None),
    ("2019-03-27", "图灵奖", "授予深度学习三位先驱", "新闻"),
    ("2019-10-30", "AlphaStar", "星际争霸 2 三族宗师级", "超越人类"),
    ("2021-06-29", "GitHub Copilot", "AI 帮程序员写代码", None),
    ("2022-04-06", "DALL·E 2", "照片级的 AI 画图", None),
    ("2022-07-12", "Midjourney", "人人都能用 AI 画画", None),
    ("2023-02-24", "LLaMA", "开放研究权重的大模型", None),
    ("2023-03-16", "百度文心一言", "国产对话大模型发布", None),
    ("2023-03-22", "千人联名信", "呼吁暂停训练更强 AI 6 个月", "新闻"),
    ("2023-03-28", "威尔·史密斯吃面", "AI 视频还扭曲得离谱", None),
    ("2023-05-01", "辛顿离开谷歌", "公开警告 AI 风险", "新闻"),
    ("2023-06-07", "AlphaDev", "排序算法提速，进了 C++ 库", "论文"),
    ("2023-11-17", "OpenAI 风波", "奥特曼被罢免，5 天后回归", "新闻"),
    ("2023-11-14", "GraphCast", "10 天全球天气预报 1 分钟算完", "论文"),
    ("2023-11-29", "GNoME", "发现 220 万新晶体材料", "论文"),
    ("2023-07-28", "RT-2", "看图听令的机器人模型", "论文"),
    ("2023-12-06", "Gemini", "谷歌多模态大模型登场", None),
    ("2023-12-14", "FunSearch", "在数学难题上找到新构造", "论文"),
    ("2024-01-17", "AlphaGeometry", "奥数几何 30 题做出 25 题", "论文"),
    ("2024-03-04", "Claude 3", "Opus 与 Sonnet 家族发布", None),
    ("2024-05-08", "AlphaFold 3", "预测蛋白与核酸小分子相互作用", "论文"),
    ("2024-06-18", "英伟达", "市值登顶全球第一", "新闻"),
    ("2024-06-20", "Claude 3.5 Sonnet", "编程能力与 Artifacts 跃升", None),
    ("2024-06-25", "ESM3", "设计全新荧光蛋白，拟 5 亿年进化", "论文"),
    ("2024-08-01", "欧盟 AI 法案", "全球首部全面 AI 法规生效", "新闻"),
    ("2024-12-20", "o3", "ARC-AGI 测试突破 87.5%", None),
    ("2024-12-26", "DeepSeek-V3", "训练算力约 558 万美元", None),
    ("2025-01-21", "星际之门", "5000 亿美元建 AI 算力基建", "新闻"),
    ("2025-02-19", "AI co-scientist", "多智能体协同提出生物医药假说", "论文"),
    ("2025-02-24", "Claude Code", "终端自主编程代理上线", None),
    ("2025-03-25", "GPT-4o 画图", "吉卜力画风刷屏全网", None),
    ("2025-03-12", "AI Scientist-v2", "AI 论文通过研讨会同行评审", "论文"),
    ("2025-04-30", "DeepSeek-Prover-V2", "Lean 4 形式化证明通过率 88.9%", "论文"),
    ("2025-05-14", "AlphaEvolve", "改进 1969 年矩阵乘法算法", "论文"),
    ("2025-05-16", "Codex", "OpenAI 云端软件工程代理", None),
    ("2025-05-22", "Claude 4", "复杂软件工程连续自主工作 7 小时", None),
    ("2025-06-25", "AlphaGenome 预览", "百万碱基基因组预测模型", "论文"),
    ("2025-07-09", "英伟达", "市值突破 4 万亿美元", "新闻"),
    ("2025-07-17", "ChatGPT agent", "整合浏览器与代码替人办事", None),
    ("2025-08-07", "GPT-5", "快答与深度推理自动路由", None),
    ("2025-08-26", "Nano Banana", "一句话精准修图刷屏", None),
    ("2025-09-17", "R1 登上《自然》", "推理阶段训练成本仅 29.4 万美元", "论文"),
    ("2025-10-06", "ChatGPT", "周活跃用户突破 8 亿", "新闻"),
    ("2025-10-29", "英伟达", "市值突破 5 万亿美元", "新闻"),
    ("2025-11-18", "Gemini 3", "多模态与深度思考再升级", None),
    ("2025-11-24", "Claude Opus 4.5", "任务长度超过 5 小时（METR）", None),
    ("2025-12-01", "DeepSeek-V3.2", "国产推理再进阶", None),
    ("2025-11-27", "DeepSeekMath-V2", "普特南 2024 测试 118/120", "论文"),
    ("2025-12-19", "Seed-Prover 1.5", "9 小时解出普特南 11/12 题", "论文"),
    ("2026-01-15", "Kimi K2.5", "最多 100 子智能体并行协作", None),
    ("2026-01-22", "文心 5.0", "2.4 万亿参数全模态大模型", None),
    ("2026-02-05", "Claude Opus 4.6", "百万上下文 · 长程任务近 12 小时", None),
    ("2026-02-05", "GPT-5.3-Codex", "早期版本已协助调试自身代码", None),
    ("2026-02-11", "Aletheia", "自主解决 4 个开放 Erdős 问题", "论文"),
    ("2026-02-16", "Qwen3.5", "397B 视觉推理 MoE 开源", None),
    ("2026-02-26", "Nano Banana 2", "多图编辑与文字渲染升级", None),
    ("2026-03-25", "Lyria 3", "文字与图像直接生成完整歌曲", None),
    ("2026-04-02", "Gemma 4", "谷歌新一代开放权重模型", None),
    ("2026-04-09", "豆包全双工语音", "边听边说抗干扰语音交互", None),
    ("2026-04-14", "Gemini Robotics", "空间推理与工业仪表读取", None),
    ("2026-04-16", "Claude Opus 4.7", "复杂软件工程与视觉加强", None),
    ("2026-04-23", "GPT-5.5", "编码、操作电脑与知识工作升级", None),
    ("2026-04-24", "DeepSeek-V4", "国产第四代旗舰预览上线", None),
    ("2026-05-19", "Gemini 3.5 Flash", "编码与长程代理主力升级", None),
    ("2026-05-25", "宇树 WVLA2.0", "干扰环境下自主整理杂乱房间", None),
    ("2026-06-09", "Claude Fable 5", "双权限旗舰底座发布", None),
    ("2026-06-09", "Embodied-R1.5", "开源具身基础模型 16 项领先", "论文"),
    ("2026-06-30", "Gemini Omni Flash", "对话式实时生成与编辑视频", None),
    ("2026-07-08", "GPT-Live-1", "全双工实时语音交互换代", None),
    ("2026-07-09", "GPT-5.6", "编码、科学计算与网络安全升级", None),
    ("2026-07-21", "红皇后哥德尔机", "剑桥团队：智能体与评委共进化", "论文"),
    ("2026-07-28", "Claude Mythos", "改进对后量子签名 HAWK 密码分析", "论文"),
    ("2026-07-30", "Gemini Robotics ER 2", "流式具身推理换代", None),
    ("2026-07-31", "Seedance 2.5", "30 秒多模态参考与视频叙事", None),
    ("2026-08-05", "SeedRealtime", "全双工实时看听说交互", None),
    ("2026-09-10", "DeepSeek-V4.1", "国产原生多模态快版上线", None),
    ("2026-09-22", "Claude Opus 5.5", "高性价比长程工程旗舰", None),
    ("2026-09-29", "GPT-6.1 Sol", "编码与专业工作全面提速", None),
    ("2026-10-13", "Gemini 4 Argon", "谷歌第四代科学与编码旗舰", None),
    ("2026-11-24", "Valiant 猜想", "Claude 独立撰写 70 页证明 VP≠VNP", "论文"),
    ("2026-12-12", "十二月数学连发", "abc、广义黎曼、Beal 等 12 份 Lean 证明", "论文"),
    # Historical & foundation flashes
    ("2023-04-05", "Segment Anything", "一键分割图像任意物体", "论文"),
    ("2024-02-15", "Gemini 1.5 Pro", "一次读入百万 token 上下文", None),
    ("2024-05-13", "宇树 G1", "人形机器人 9.9 万元起", None),
    ("2024-09-19", "Qwen2.5", "国产开源模型家族", None),
    ("2025-04-29", "Qwen3", "开源模型支持深度思考模式", None),
    ("2024-11-25", "MCP", "AI 连接各类工具的统一开放协议", None),
    ("2024-12-04", "Genie 2", "一张图生成可玩的 3D 世界", "论文"),
    ("2024-12-11", "Gemini 2.0", "面向智能体时代的新底座", None),
    ("2024-12-16", "Veo 2", "最高 4K 视频生成", None),
    ("2018-03-27", "World Models", "让 AI 在自己的梦境里学习", "论文"),
    ("2019-11-19", "MuZero", "不给规则，自学环境模型", "论文"),
    ("2020-10-22", "ViT", "图片切块交给 Transformer", "论文"),
    ("2021-01-05", "CLIP", "图文联合学习，零样本识图", "论文"),
    ("2022-12-19", "DiT", "扩散模型换上 Transformer 架构", "论文"),
    ("2024-10-31", "π0", "一个模型控制多种机器人", "论文"),
    ("2025-01-06", "NVIDIA Cosmos", "面向机器人的世界基础模型", None),
    ("2025-04-02", "DreamerV3", "从零在《我的世界》挖到钻石", "论文"),
    ("2025-06-11", "V-JEPA 2", "看视频学出物理世界模型", "论文"),
    ("2023-08-30", "Swift 无人机", "竞速击败人类世界冠军", "超越人类"),
    ("2024-06-06", "快手可灵", "国产视频生成破圈", None),
    ("2025-06-11", "字节 Seedance 1.0", "视频生成榜单双第一", None),
    ("2025-09-30", "Sora 2", "App 不到 5 天下载破百万", None),
    ("2022-09-21", "Whisper", "开源多语种语音识别", None),
    ("2022-10-05", "AlphaTensor", "强化学习发现更快矩阵乘法", "论文"),
    ("1974-08-15", "Werbos", "论文提出反向传播雏形", "论文"),
    ("1979-07-15", "BKG 9.8", "7 比 1 战胜双陆棋世界冠军", "超越人类"),
    ("1980-04-15", "新认知机", "卷积神经网络前身", "论文"),
    ("1982-04-15", "Hopfield 网络", "42 年后获诺贝尔物理学奖", "论文"),
    ("1985-03-01", "玻尔兹曼机", "能量模型与随机网络基石", "论文"),
    ("1989-05-01", "Q 学习", "强化学习经典算法", "论文"),
    ("1989-12-01", "LeNet 读邮编", "卷积网络识别手写数字", "论文"),
]

FL_LIFE = round(3.0 * _S, 3)
FL_LIFE_FAST = round(2.2 * _S, 3)
CD_FROM = 2017.45

TFs = (2017.45, "Transformer")
FLASH_SRC = {
    "Hopfield 网络": [(1943.95, "神经元模型")], "LeNet 读邮编": [(1980.29, "新认知机"), (1986.78, "反向传播")],
    "DQN": [(1989.33, "Q 学习"), (2012.75, "AlexNet")], "玻尔兹曼机": [(1982.29, "Hopfield 网络")],
    "GPT-1": [TFs], "GPT-2": [TFs, (2018.43, "GPT-1")], "LLaMA": [TFs], "Gemini": [TFs], "Claude 3": [TFs],
    "DALL·E 2": [(2015.2, "扩散模型"), (2021.01, "DALL·E")], "Midjourney": [(2015.2, "扩散模型")],
    "快手可灵": [(2022.965, "DiT")], "字节 Seedance 1.0": [(2022.965, "DiT")],
    "Sora 2": [(2024.124, "Sora")], "Seedance 2.5": [(2026.145, "Seedance 2.0")], "Veo 2": [(2015.2, "扩散模型")],
    "ViT": [TFs], "CLIP": [TFs], "DiT": [TFs, (2015.2, "扩散模型")],
    "Genie 2": [(2024.15, "Genie")], "π0": [(2023.57, "RT-2")], "NVIDIA Cosmos": [(2018.24, "World Models")],
    "DreamerV3": [(2018.24, "World Models")], "V-JEPA 2": [(2018.24, "World Models")],
    "MuZero": [(2017.79, "AlphaGo Zero")], "GPT-4o 画图": [(2024.36, "GPT-4o")],
    "AlphaFold 3": [(2020.91, "AlphaFold 2")], "ESM3": [TFs], "DeepSeek-V3": [TFs], "o3": [(2024.70, "o1")],
    "Codex": [(2021.49, "GitHub Copilot")], "Claude Code": [(2021.49, "GitHub Copilot")],
    "AlphaEvolve": [(2023.95, "FunSearch")], "R1 登上《自然》": [(2025.05, "DeepSeek-R1")],
    "DeepSeekMath-V2": [(2025.05, "DeepSeek-R1")], "GPT-5": [(2024.36, "GPT-4o"), (2024.70, "o1")],
    "AlphaGeometry": [TFs], "RT-2": [TFs], "威尔·史密斯吃面": [(2015.2, "扩散模型")],
    "Claude 3.5 Sonnet": [(2024.17, "Claude 3")],
    "Valiant 猜想": [(2026.826, "ETH 反证")],
    "十二月数学连发": [(2026.765, "722 篇手稿")],
}

KEEP = [
    (1950.8, "图灵测试"), (1956.6, "达特茅斯会议"), (1958.55, "感知机"), (1975.0, "第一次寒冬"),
    (1986.78, "反向传播"), (1987.2, "第二次寒冬"), (1997.37, "深蓝"), (2012.75, "AlexNet"),
    (2016.2, "AlphaGo"), (2017.45, "Transformer"), (2020.41, "GPT-3"), (2020.91, "AlphaFold 2"),
    (2022.915, "ChatGPT"), (2023.2, "GPT-4"), (2024.36, "GPT-4o"), (2024.70, "o1"),
    (2025.05, "DeepSeek-R1"), (2025.55, "奥数金牌"), (2025.88, "编程智能体"),
    (2026.075, "AlphaGenome"), (2026.122, "人形机器人"), (2026.612, "万亿开源"),
    (2026.690, "Navier–Stokes"), (2026.886, "黎曼猜想"), (2026.966, "BSD 猜想"),
]

LANDMARKS = [
    (1943.95, "1943", "神经元模型"), (1950.8, "1950", "图灵测试"), (1956.6, "1956", "达特茅斯会议"),
    (1958.55, "1958", "感知机"), (1975.5, "1974", "第一次寒冬"), (1986.78, "1986", "反向传播"),
    (1989.0, "1987", "第二次寒冬"), (1997.37, "1997", "深蓝"), (2012.75, "2012", "AlexNet"),
    (2016.2, "2016", "AlphaGo"), (2017.45, "2017", "Transformer"), (2020.91, "2020", "AlphaFold 2"),
    (2022.915, "2022.11", "ChatGPT"), (2023.2, "2023.03", "GPT-4"), (2024.70, "2024.09", "o1"),
    (2025.05, "2025.01", "DeepSeek-R1"), (2025.55, "2025.07", "奥数金牌"),
    (2026.075, "01.28", "AlphaGenome"), (2026.122, "02.16", "人形机器人"),
    (2026.690, "09.08", "Navier–Stokes"), (2026.886, "11.20", "黎曼猜想"),
    (2026.966, "12.19", "BSD & Science"), (STORY_END, STORY_END_DATE.strftime("%m.%d"), "最新"),
]


def fl_life(year: float) -> float:
    return FL_LIFE_FAST if year > 2022.95 else FL_LIFE


@lru_cache(None)
def data() -> dict:
    beats_t = tuple((bt["year"], bt.get("major", 0), bt.get("lift", 0)) for bt in BEATS)
    flash_t = tuple((d, tag) for d, _, _, tag in FLASH)
    return build_curve(beats_t, flash_t)


def I(t):
    return np.interp(t, GRID, data()["idx"])


@lru_cache(None)
def flashes() -> list[dict]:
    ts = np.linspace(0.0, DURATION + 10.0, max(12000, int(DURATION * 200) + 1))
    ys = np.maximum.accumulate(story_vec(ts))
    out = []
    for d, name, txt, tag in FLASH:
        y = date_to_year(d)
        i = int(np.searchsorted(ys, y))
        if i >= len(ts):
            continue
        q = [int(x) for x in d.split("-")]
        out.append(
            dict(
                t=round(float(ts[i]), 3),
                year=y,
                name=name,
                text=txt,
                tag=tag,
                dl=f"{q[1]:02d}.{q[2]:02d}" if q[0] >= 2026 else f"{q[0]}.{q[1]:02d}",
            )
        )
    return out


def flash_layout(t: float, hxp: float, hyp: float, y0: float | None = None):
    from .config import smooth

    act = sorted([f for f in flashes() if 0 <= t - f["t"] < fl_life(f["year"])], key=lambda f: -f["t"])
    act = act[:6] if act and act[0]["year"] > 2022.95 else act[:5]
    out = []
    y = y0 if (y0 is not None and act and act[0]["year"] > 2022.95) else hyp + (180 if act and act[0]["year"] > 2022.95 else 128)
    for f in act:
        age = t - f["t"]
        life = fl_life(f["year"])
        a = float(smooth(age / 0.15)) * (1 - float(smooth((age - life + 0.5) / 0.5)))
        h = 76 if (f["text"] or f["tag"]) else 46
        k = float(smooth(age / 0.25))
        out.append((f, y - (1 - k) * 0.7 * h, a * k * k, h))
        y += h * k
    return out
