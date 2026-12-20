"""Story timeline (1943 – present), milestone nodes, side flashes, and closing sequences."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import IMG_DIR
from .data_loader import GRID, STORY_END, STORY_END_DATE, build_curve, date_to_year

# Independent documentary pacing constants (decoupled from any external audio beat grid)
PACING_UNIT = 0.96
PHOTO_SPAN = 8.5

# Story clock keyframes: (video_seconds, story_year)
KEYS = [
    (0, 1943.0), (1.37, 1943.95), (3, 1944.3), (5.248, 1945.49), (6.9, 1945.8), (9.102, 1950.8), (10.8, 1951.1),
    (16.834, 1956.6), (18.5, 1956.9), (20.689, 1958.55), (22.4, 1958.9), (28.421, 1966.05), (30.1, 1966.4),
    (32.276, 1969.05), (34, 1969.6), (36.153, 1973.4), (37.9, 1973.7), (43.886, 1975.0),
    (55.472, 1980.0), (59.349, 1980.45),
    (61.058, 1980.8), (67.082, 1983.5), (70.936, 1986.78), (72.558, 1986.95), (78.668, 1987.2), (90.255, 1990.5),
    (94.11, 1992.3), (95.758, 1992.6), (101.842, 1995.5),
    (105.72, 1997.37), (107.358, 1997.55), (109.597, 1997.9), (111.158, 1998.1), (113.452, 1998.9), (114.958, 1999.3),
    (117.306, 2006.5), (118.858, 2006.8), (121.161, 2009.4), (122.658, 2009.7), (125.039, 2012.75), (126.758, 2012.95),
    (128.893, 2013.2), (132.771, 2014.45), (134.467, 2014.6), (136.625, 2015.9), (138.267, 2016.0), (144.358, 2016.2),
    (148.212, 2016.55), (152.078, 2017.08), (153.758, 2017.22), (155.944, 2017.45), (157.667, 2017.6), (159.799, 2017.79),
    (161.458, 2017.85), (163.677, 2018.82), (167.531, 2019.28), (169.267, 2019.6), (171.398, 2020.41), (173.058, 2020.55),
    (175.263, 2020.91), (176.967, 2020.96), (179.128, 2021.01), (180.758, 2021.12), (182.996, 2022.6), (184.667, 2022.62),
    (186.85, 2022.66), (188.558, 2022.7),
    (194.582, 2022.86), (197.958, 2022.865), (198.437, 2022.915),  # the stop before ChatGPT
    (200.267, 2022.98), (202.315, 2023.2), (203.958, 2023.45), (205.058, 2023.85), (206.169, 2024.124), (207.858, 2024.2), (210.047, 2024.36),
    (211.658, 2024.42), (213.901, 2024.56), (215.667, 2024.6), (217.779, 2024.70), (219.467, 2024.73), (221.634, 2024.77),
    (223.558, 2024.79), (225.498, 2024.806), (227.158, 2024.9), (229.366, 2025.05), (231.067, 2025.1), (233.22, 2025.195),
    (234.958, 2025.22), (237.098, 2025.25), (238.858, 2025.3), (240.953, 2025.38), (242.558, 2025.42), (244.807, 2025.55),
    (246.558, 2025.57), (248.685, 2025.595), (252.548, 2025.68), (256.417, 2025.88), (260.258, 2026.079), (264.126, 2026.118),
    (268.004, 2026.173),
    (271.858, 2026.265), (273.158, 2026.28), (275.736, 2026.385), (276.867, 2026.40), (279.591, 2026.585), (280.667, 2026.6),
    (283.446, 2026.69), (284.867, 2026.71), (287.324, 2026.765),
    (288.70, 2026.785), (291.178, 2026.819),
    (292.60, 2026.824), (295.033, 2026.830),
    (296.50, 2026.855), (298.887, 2026.886),
    (300.40, 2026.905), (302.765, 2026.947),
    (304.20, 2026.956), (306.620, 2026.966),
    (308.60, STORY_END), (345.0, STORY_END + 1e-4),
]

_story = PchipInterpolator([k[0] for k in KEYS], [k[1] for k in KEYS], extrapolate=True)


def story(t: float) -> float:
    return min(float(_story(t)), STORY_END)


def story_vec(ts: np.ndarray) -> np.ndarray:
    return np.minimum(_story(ts), STORY_END)


def B(at: float, year: float, label: str, title: str, desc: str, **kw) -> dict:
    return dict(at=at, year=year, label=label, title=title, desc=desc, **kw)


BEATS = [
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
      story="DEC 的配置系统，每年净回报估计超过四千万美元"),
    B(70.936, 1986.78, "反向传播", "反向传播 · 1986", "把误差从后往前一层层传回去修正，多层神经网络终于能训练",
      viz="backprop", image="backprop_p1.png",
      echo=[(1958.55, "感知机"), (1969.05, "异或难题"), (1974.62, "Werbos 1974")],
      story="方法有了，可当年的算力和数据都撑不起大网络", fore="这个方法还要等 26 年，等来显卡"),
    B(78.668, 1987.2, "第二次寒冬", "第二次 AI 寒冬 · 1987–1993", "专家系统又贵又难维护，专用电脑市场崩溃，AI 再次失宠",
      card=True, setback=True, image="symbolics_lisp_chm.jpg"),
    B(94.11, 1992.3, "TD-Gammon 自学双陆棋", "TD-Gammon 自学双陆棋 · 1992", "自己和自己反复对弈，下到接近人类高手",
      viz="selfplay", echo=[(1986.78, "反向传播")], story="从零自学到中级，加上特征后接近顶尖"),
    B(105.72, 1997.37, "深蓝", "深蓝 · 1997", "IBM 超级计算机，靠海量搜索下棋",
      viz="tree", image="deep_blue_chm.jpg", first="第一次，电脑战胜国际象棋世界冠军", cat="超越人类",
      story="六局 3½ 比 2½。卡斯帕罗夫：我失去了斗志", fore="围棋，还要再守 19 年"),
    B(109.597, 1997.9, "LSTM 长短期记忆网络", "LSTM 长短期记忆网络 · 1997", "给网络加上「记忆格」",
      viz="lstm", story="后来撑起了语音识别和机器翻译", echo=[(1986.78, "反向传播")]),
    B(113.452, 1998.9, "卷积网络", "卷积网络 · 1998", "小窗口滑过图片找特征",
      viz="conv", image="lenet5_fig.png",
      echo=[(1980.29, "新认知机"), (1986.78, "反向传播"), (1989.92, "LeNet 1989")],
      story="已商用，每天读几百万张支票"),
    B(117.306, 2006.5, "深度学习", "深度学习 · 2006", "多层网络重新被训练起来",
      viz="layers", image="dl2006_p1.png", story="1969 年被冷落的神经网络，又回来了",
      echo=[(1969.05, "神经网络遭质疑"), (1986.78, "反向传播")]),
    B(121.161, 2009.4, "ImageNet 图像数据集", "ImageNet 图像数据集 · 2009", "几百万张标注好的图片",
      viz="mosaic", image="imagenet_p1.png", story="320 万张图、5247 类：为深度学习的爆发备好了数据"),
    B(125.039, 2012.75, "AlexNet 深度卷积网络", "AlexNet 深度卷积网络 · 2012", "认图错误率 15.3%，第二名 26.2%",
      viz="cnn", image="alexnet_p1.png", major=30, story="1986 年的反向传播，终于等来了显卡算力",
      echo=[(1969.05, "神经网络遭质疑"), (1986.78, "反向传播"), (1998.9, "卷积网络"), (2009.4, "ImageNet")]),
    B(132.771, 2014.45, "GAN 生成对抗网络", "GAN 生成对抗网络 · 2014", "一个网络造假，一个网络识假，越练越逼真",
      viz="gan", image="gan_p1.png|gan_samples.png", echo=[(2012.75, "AlexNet")],
      story="论文里的人脸和数字，都是它自己画的", cat="生成"),
    B(136.625, 2015.9, "ResNet 残差网络", "ResNet 残差网络 · 2015", "网络能叠到 152 层深",
      viz="resnet", image="resnet_p1.png", story="认图错误率降到 3.57%，人类约 5%",
      echo=[(1958.55, "感知机"), (2012.75, "AlexNet")]),
    B(144.358, 2016.2, "AlphaGo", "AlphaGo · 2016", "人类下了两千多年的围棋，它 4:1 赢了李世石",
      viz="mcts", image="press/alphago_lee_sedol.png", first="第一次，AI 下围棋赢了顶尖棋手",
      major=45, cat="超越人类", echo=[(1992.3, "TD-Gammon"), (1997.37, "深蓝"), (2012.75, "AlexNet")],
      story="李世石：只是我输了，不是人类输了"),
    B(152.078, 2017.08, "Libratus 德州扑克", "Libratus 德州扑克 · 2017.01", "一对一德州扑克，对战四位顶尖职业选手",
      readout=("12 万手", "20 天对局，AI 赢了"), first="第一次，AI 在德州扑克里赢了顶尖职业选手",
      story="扑克要猜对手的牌、会诈唬，它都学会了", major=15, cat="超越人类"),
    B(155.944, 2017.45, "Transformer 注意力机制", "Transformer 注意力机制 · 2017",
      "谷歌提出：每个词都「关注」句子里的其他词；ChatGPT 里的 T 就是它",
      viz="attention", image="attention_p1.png", first="后来的大模型，几乎都建在它上面",
      story="论文标题 Attention Is All You Need\n意思是：注意力就是你所需要的一切",
      fore="仅仅 5 年后，它撑起了 ChatGPT", major=120, echo=[(1997.9, "LSTM")],
      claude="ponder", claude_tag="Claude 小姐 · 时代地基"),
    B(159.799, 2017.79, "AlphaGo Zero", "AlphaGo Zero · 2017", "不看人类棋谱，从零开始自己和自己下",
      viz="elo", image="agz_p1.png", story="100 比 0，战胜击败李世石的那一版", major=40,
      echo=[(1992.3, "TD-Gammon"), (2015.9, "ResNet"), (2016.2, "AlphaGo")]),
    B(163.677, 2018.82, "BERT 语言理解模型", "BERT 语言理解模型 · 2018", "谷歌：先读海量文本，做「完形填空」",
      viz="cloze", image="bert_p1.png", echo=[(2017.45, "Transformer")]),
    B(167.531, 2019.28, "OpenAI Five 电竞", "OpenAI Five 电竞 · 2019.04", "5 个 AI 组队打电竞游戏 Dota 2",
      readout=("2 : 0", "击败世界冠军战队 OG"), image="openai_five_p1.png",
      echo=[(1997.9, "LSTM"), (2017.79, "AlphaGo Zero")],
      first="第一次，AI 在电竞比赛里击败世界冠军", story="训练时自己和自己打了相当于 4.5 万年的游戏",
      major=20, cat="超越人类"),
    B(171.398, 2020.41, "GPT-3 大语言模型", "GPT-3 大语言模型 · 2020", "1750 亿个参数，只做一件事：猜下一个词",
      viz="params", image="gpt3_p1.png", story="它为两年后的 ChatGPT 打下了基础", major=80,
      echo=[(2017.45, "Transformer"), (2017.92, "百度 · 规模定律"), (2018.43, "GPT-1"), (2019.12, "GPT-2")]),
    B(175.263, 2020.91, "AlphaFold 2 蛋白质结构", "AlphaFold 2 · 2020", "从氨基酸序列算出蛋白质的三维结构",
      viz="protein", image="press/alphafold_structure.jpg", echo=[(2017.45, "Transformer")],
      story="蛋白质评测创始人：这个问题我们卡了将近五十年", fore="这项工作，后来拿了 2024 年诺贝尔化学奖"),
    B(179.128, 2021.01, "DALL·E 文字生成图像", "DALL·E 文字生成图像 · 2021", "输入一句话，画出从没存在过的图",
      card=True, image="press/dalle_radish.jpg", echo=[(2017.45, "Transformer"), (2020.41, "GPT-3")],
      story="官方示例：一只穿芭蕾舞裙、遛狗的萝卜宝宝", cat="生成"),
    B(182.996, 2022.6, "Stable Diffusion 开源", "Stable Diffusion 开源 · 2022.08",
      "从一团噪声开始一步步去噪，还原出图像；模型开源，普通显卡就能跑",
      viz="diffusion", image="ldm_samples.png", story="2015 年提出的扩散模型，冷门多年后成了主角", major=40,
      echo=[(2014.45, "GAN"), (2015.2, "扩散模型 · 2015"), (2017.45, "Transformer"), (2021.01, "DALL·E")], cat="生成"),
    B(186.85, 2022.66, "AI 画作夺冠", "AI 画作夺冠 · 2022.08", "Midjourney 生成的画，拿下美国州博览会美术比赛数字艺术类第一名",
      card=True, image="press/theatre_opera_spatial.jpg", story="两位评委事后说，当时不知道 Midjourney 是 AI", cat="生成"),
    B(198.437, 2022.915, "ChatGPT", "ChatGPT · 2022.11", "基于 GPT-3.5 的聊天助手；两个月，月活用户估计破亿",
      readout=("GPT-3.5 上线", "5 天，100 万用户"), image="press/altman_tweet_card.png",
      story="1966 年的 ELIZA 只会套模板；56 年后，AI 真的会聊天了", major=150, cat="对话",
      echo=[(1966.05, "ELIZA"), (2017.45, "Transformer"), (2020.41, "GPT-3")],
      claude="breakthrough", claude_tag="Claude 小姐 · 时间加速"),
    B(202.315, 2023.2, "GPT-4", "GPT-4 · 2023.03", "能看懂图片，推理更强",
      viz="bars:gpt4", image="gpt4_exams.png", story="模拟律师资格考试：从后 10% 到前 10%", major=90, cat="大模型",
      echo=[(2017.45, "Transformer"), (2022.915, "ChatGPT")]),
    B(206.169, 2024.124, "Sora 视频生成", "Sora 视频生成 · 2024.02", "研究预览：一句话生成最长约一分钟的视频",
      viz="video", story="技术报告的标题：视频生成模型是世界模拟器", lift=40, cat="视频",
      echo=[(2015.2, "扩散模型"), (2017.45, "Transformer"), (2022.965, "DiT"), (2023.24, "吃面 · 2023")]),
    B(210.047, 2024.36, "GPT-4o", "GPT-4o · 2024.05", "文字、声音、图像，一个模型实时对话",
      viz="voice", image="gpt4o_card_p1.png", story="平均 320 毫秒回应，和人与人对话差不多", major=60, cat="语音",
      echo=[(2016.8, "语音识别"), (2017.45, "Transformer"), (2023.2, "GPT-4")]),
    B(213.901, 2024.56, "奥数银牌水平", "AlphaProof · 2024.07", "国际数学奥赛，银牌水平",
      readout=("28/42", "国际数学奥赛 · 银牌水平"), story="差 1 分到金牌线", lift=40, cat="数学",
      echo=[(2017.79, "AlphaGo Zero"), (2024.04, "AlphaGeometry")]),
    B(217.779, 2024.70, "o1 推理模型", "o1 推理模型 · 2024.09", "先一步步想，再回答",
      viz="bars:o1", image="o1_card_p1.png", echo=[(2023.2, "GPT-4")], story="想得越久，答得越准", lift=60, cat="推理"),
    B(221.634, 2024.77, "诺贝尔奖", "2024 诺贝尔奖", "物理学奖、化学奖都颁给了 AI 相关研究",
      card=True, image="press/nobel_hinton.jpg|press/nobel_hassabis.jpg",
      story="1986 年反向传播论文的作者之一辛顿，38 年后拿了物理学奖",
      echo=[(1943.95, "神经元模型"), (1982.29, "Hopfield 网络"), (1985.17, "玻尔兹曼机"), (1986.78, "反向传播"), (2020.91, "AlphaFold 2")],
      lift=30, cat="科学"),
    B(225.498, 2024.806, "AI 操作电脑", "AI 操作电脑 · 2024.10", "Claude 能看屏幕、动鼠标、敲键盘，像人一样用电脑",
      viz="computer", echo=[(2024.47, "Claude 3.5 Sonnet")],
      story="一个月后，Anthropic 又开源了 MCP：让 AI 接上各种工具", lift=30, cat="智能体",
      claude="ponder", claude_tag="Claude 小姐 · 动手操作"),
    B(229.366, 2025.05, "DeepSeek-R1", "DeepSeek-R1 · 2025.01", "国产开源推理模型，登顶美国 App Store 免费榜",
      viz="bars:r1", image="deepseek_r1_p1.png", story="一周后，英伟达单日跌 17%，市值蒸发约 5890 亿美元",
      major=80, cat="开源", echo=[(2017.79, "AlphaGo Zero"), (2024.70, "o1"), (2024.98, "DeepSeek-V3")]),
    B(233.22, 2025.195, "具身智能", "Gemini Robotics · 2025.03", "机器人听懂一句话就动手，没见过的任务也能做",
      viz="robot", story="1958 年的报纸就写过：它将来能走、能说、能看",
      echo=[(1958.55, "感知机"), (2017.45, "Transformer"), (2023.57, "RT-2"), (2024.83, "π0")], lift=40, cat="具身"),
    B(237.098, 2025.25, "图灵测试被通过", "图灵测试被通过 · 2025.03", "三方对话测试中，GPT-4.5 比真人更像真人",
      first="第一次，AI 通过了标准的三方图灵测试", major=120, viz="bars:turing", image="turing2025_fig2.png",
      story="图灵 1950 年提出的测试，75 年后被 AI 通过",
      echo=[(1950.8, "图灵测试"), (1966.05, "ELIZA"), (2022.915, "ChatGPT")], cat="对话",
      claude="breakthrough", claude_tag="Claude 小姐 · 75 年回响"),
    B(240.953, 2025.38, "AI 视频", "AI 生成视频 · 2025.05", "同一个题目「威尔·史密斯吃面」：两年，从扭曲变成以假乱真",
      card=True, image="press/willsmith_2023_2025.png", story="2025 年的 Veo 3，还能同时生成声音",
      echo=[(2015.2, "扩散模型"), (2023.24, "吃面 · 2023"), (2024.124, "Sora")], lift=50, cat="视频"),
    B(244.807, 2025.55, "奥数金牌水平", "国际数学奥赛 · 2025.07", "金牌水平",
      viz="bars:imo", first="第一次，AI 拿到官方认证的奥数金牌", major=150, story="一年前还是银牌，差 1 分",
      echo=[(2024.04, "AlphaGeometry"), (2024.56, "银牌 · 2024"), (2024.70, "o1")], cat="数学",
      claude="breakthrough", claude_tag="Claude 小姐 · 数学跃迁"),
    B(248.685, 2025.595, "世界模型", "Genie 3 世界模型 · 2025.08", "一句话生成一个世界，还能实时走进去、和它互动",
      viz="world", image="world_models_p1.png", story="2018 年的论文《World Models》：让 AI 在自己的「梦」里学习",
      lift=50, cat="世界模型", echo=[(2018.24, "World Models"), (2019.88, "MuZero"), (2024.124, "Sora"), (2024.93, "Genie 2")]),
    B(252.548, 2025.68, "ICPC 编程竞赛全对", "ICPC 编程竞赛 · 2025.09", "世界总决赛：12 道题全部做对",
      viz="bars:icpc", echo=[(2021.49, "GitHub Copilot"), (2024.70, "o1")], lift=50, cat="超越人类"),
    B(256.417, 2025.88, "AI 编程智能体", "AI 编程智能体 · 2025", "Claude Code、Codex：自己读代码、改代码、跑测试",
      readout=("90%", "很多团队的代码由 AI 写"), story="Anthropic CEO 2025.10：很多团队如此，但不是每个团队",
      echo=[(1945.49, "冯·诺依曼结构"), (2021.49, "GitHub Copilot"), (2024.806, "AI 操作电脑"), (2025.146, "Claude Code")],
      lift=80, cat="编程", claude="ponder", claude_tag="Claude Code"),
    B(260.258, 2026.079, "任务长度翻倍", "AI 能独立完成的任务 · 2026.01",
      "AI 有一半把握完成的任务长度：2019 年起约 7 个月翻一倍，2023 年起约 4 个月",
      viz="metr", image="metr_fig1.png", story="GPT-4：3.5 分钟\nClaude Opus 4.5：5 小时 20 分", lift=60, cat="智能体"),
    B(264.126, 2026.118, "字节 Seedance 2.0", "字节跳动 Seedance 2.0 · 2026.02", "画面和声音一起生成，还能多镜头叙事",
      viz="video_av", story="片段全网疯传，迪士尼发出停止侵权函", lift=50, cat="视频",
      echo=[(2024.124, "Sora"), (2025.38, "AI 视频"), (2025.44, "Seedance 1.0")]),
    B(268.004, 2026.173, "GPT-5.4", "GPT-5.4 · 2026.03", "OpenAI 第一个原生会操作电脑的通用模型",
      viz="bars:gpt54", story="超过了人类基线 72.4%", echo=[(2024.806, "AI 操作电脑")], lift=50, cat="超越人类"),
    B(271.858, 2026.265, "Claude Mythos 突破沙盒", "Claude Mythos · 2026.04",
      "测试中被要求逃出沙盒，它做到了，还给研究员发了邮件",
      viz="sandbox", story="同一个模型，在各大操作系统和浏览器里\n找出了数千个零日漏洞", lift=60, cat="安全",
      claude="ponder", claude_tag="Claude Mythos"),
    B(275.736, 2026.385, "推翻 Erdős 猜想", "Erdős 单位距离猜想 · 2026.05", "1946 年的数学猜想，被 AI 找到反例",
      viz="unitdist", image="erdos_p1.png", echo=[(2023.95, "FunSearch"), (2025.365, "AlphaEvolve")],
      story="高尔斯：这无疑是人工智能数学的一座里程碑", lift=80, cat="数学",
      claude="ponder", claude_tag="Claude 小姐 · 数学拐点"),
    B(279.591, 2026.585, "十项数学成果", "OpenAI 十项数学成果 · 2026.08", "一次公布十项研究级数学进展，每项都附机器可检验的证明",
      viz="math10", image="ten_advances_p1.png", echo=[(2026.385, "Erdős")], lift=80, cat="数学"),
    B(283.446, 2026.69, "Navier–Stokes 方程", "Navier–Stokes 方程 · 2026.09", "千禧年难题：AI 给出了一个解答",
      viz="ns", story="克雷研究所：「看来已经被解决」，评审仍在进行", major=240, cat="千禧难题",
      echo=[(1956.6, "达特茅斯会议"), (2025.55, "奥数金牌"), (2026.385, "Erdős")],
      claude="breakthrough", claude_tag="Claude 小姐 · 千禧破冰"),
    B(287.324, 2026.765, "719 篇数学手稿", "OpenAI · 2026.10", "公开的数学手稿，涵盖 372 个成果族，部分仍在验证",
      readout=("719 篇", "数学手稿 · 372 个成果族"),
      echo=[(2026.585, "十项数学成果"), (2026.69, "Navier–Stokes")], lift=100, cat="数学"),
    B(291.178, 2026.819, "推翻指数时间假设", "指数时间假设 ETH · 2026.10",
      "OpenAI 与 Anthropic 同日发布 Lean 反证，给出更快的 3-SAT 算法",
      viz="eth", story="动摇计算复杂性理论 27 年的基石；原提出者正领衔核验",
      major=120, cat="数学", echo=[(1950.8, "图灵测试"), (2026.585, "十项数学成果")],
      claude="ponder", claude_tag="Claude × 复杂性理论"),
    B(295.033, 2026.830, "杨-米尔斯存在性", "杨-米尔斯存在性 · 2026.10",
      "OpenAI 公布四维纯杨-米尔斯存在性 Lean 证明",
      viz="yangmills", story="11 月获诺奖得主格罗斯领衔委员会核验形式化；质量间隙仍待解",
      major=130, cat="千禧进展", echo=[(2026.69, "Navier–Stokes"), (2026.765, "数学手稿")]),
    B(298.887, 2026.886, "黎曼猜想", "黎曼猜想 · 2026.11",
      "Alpöge 与 Claude 合作，公布 1700 万行 Lean 形式化证明",
      viz="riemann", first="困扰数学界 167 年的千禧难题，通过 Lean 验证",
      story="11 月 21 日通过 Lean FRO 与 Mathlib 验证；学界仍在消化审读",
      major=280, cat="千禧难题",
      echo=[(2025.55, "奥数金牌"), (2026.69, "Navier–Stokes"), (2026.765, "数学手稿")],
      claude="riemann", claude_tag="Claude × 黎曼猜想"),
    B(302.765, 2026.947, "十二月数学连发", "OpenAI 十二月数学连发 · 2026.12",
      "连发 abc 猜想、广义黎曼、Beal 猜想等十余项 Lean 4 证明",
      viz="math_dec", story="《Science》将「AI 变革数学研究」评为 2026 年度头号科学突破",
      major=140, cat="数学", echo=[(2026.585, "十项数学成果"), (2026.886, "黎曼猜想")]),
    B(306.620, 2026.966, "BSD 猜想", "BSD 猜想 · 2026.12",
      "OpenAI 发布 893 页论文，宣称证明有理数域 BSD 秩猜想",
      viz="bsd", first="百日之内，又一道千禧难题迎来 AI 形式化解答",
      story="领导系数尚未完全覆盖；克雷研究所评审仍在进行",
      major=280, cat="千禧难题",
      echo=[(2026.69, "Navier–Stokes"), (2026.886, "黎曼猜想"), (2026.947, "十二月连发")],
      claude="breakthrough", claude_tag="Claude 小姐 · 数学 2.0"),
]


def has_img(name: str | None) -> bool:
    return bool(name) and all((IMG_DIR / n).exists() for n in name.split("|"))


INJECT = PACING_UNIT
for _i, _b in enumerate(BEATS):
    gap_prev = _b["at"] - BEATS[_i - 1]["at"] if _i else 8.0
    lead = _b.get("lead_fixed") or max(2.0, min(5.5, 0.6 * gap_prev))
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

STOP = (194.582, 198.437)  # pause before ChatGPT
WALL = (309.45, 310.613)   # manuscript wall builds up and breaks through
OVERVIEW = (312.60, 314.52)
EXCUSE = (310.613, OVERVIEW[0] + 0.3)

CLOSING = [
    ("从只会套模板，到真正会聊天", "56 年"),
    ("从连「异或」都算不了，到下赢围棋世界冠军", "47 年"),
    ("从会聊天，到拿奥数金牌", "不到 3 年"),
    ("从吃面都吃不明白，到视频以假乱真", "2 年"),
    ("从奥数银牌，到金牌", "1 年"),
    ("从推翻数学猜想，到首攻千禧年难题", "111 天"),
    ("从纳维-斯托克斯，到黎曼与 BSD 猜想", "仅 102 天"),
]
CLOSING_T0 = round(OVERVIEW[1] + 1.8 * PACING_UNIT, 3)
CLOSING_TS = [round(CLOSING_T0 + 2.0 * PACING_UNIT * k, 3) for k in range(len(CLOSING))]
QUESTION_T = round(CLOSING_TS[-1] + 2.0 * PACING_UNIT, 3)
FADE = (round(QUESTION_T + 3.4, 3), round(QUESTION_T + 4.6, 3))
DURATION = round(FADE[1], 2)

for _b in BEATS:
    if _b["open"] < STOP[1] and _b["at"] >= STOP[1]:
        _b["open"], _b["lead"] = STOP[1] - 0.25, _b["at"] - (STOP[1] - 0.25)
for _i, _b in enumerate(BEATS):
    _b["close"] = BEATS[_i + 1]["open"] if _i + 1 < len(BEATS) else _b["at"] + 4.4
    if _i + 1 < len(BEATS) and BEATS[_i + 1]["open"] >= STOP[1] - 0.3 and _b["at"] < STOP[0]:
        _b["close"] = min(_b["close"], STOP[0])

# Smaller breakthroughs popping into the side feed
FLASH = [
    ("1946-02-14", "ENIAC", "第一台通用电子计算机", None),
    ("2011-02-16", "IBM 沃森", "问答节目赢了人类冠军", "超越人类"),
    ("2012-06-26", "谷歌大脑", "1.6 万个 CPU 自学认出猫", None),
    ("2013-12-19", "DQN", "看着屏幕，自学打游戏", None),
    ("2014-01-26", "谷歌收购 DeepMind", "", "新闻"),
    ("2015-02-06", "ImageNet 认图", "准确率首次超过人类", "超越人类"),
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
    ("2019-10-30", "AlphaStar", "星际争霸 2 宗师级", "超越人类"),
    ("2021-06-29", "GitHub Copilot", "AI 帮程序员写代码", None),
    ("2022-04-06", "DALL·E 2", "照片级的 AI 画图", None),
    ("2022-07-12", "Midjourney", "人人都能用 AI 画画", None),
    ("2023-02-24", "LLaMA", "开放权重的大模型", None),
    ("2023-03-16", "百度文心一言", "国产对话大模型发布", None),
    ("2023-03-22", "千人联名信", "呼吁暂停训练更强 AI 6 个月", "新闻"),
    ("2023-03-28", "威尔·史密斯吃面", "AI 视频还扭曲得离谱", None),
    ("2023-05-01", "辛顿离开谷歌", "公开警告 AI 风险", "新闻"),
    ("2023-06-07", "AlphaDev", "排序算法提速，进了 C++ 库", "论文"),
    ("2023-11-17", "OpenAI 风波", "奥特曼被罢免，5 天后回归", "新闻"),
    ("2023-11-14", "GraphCast", "10 天预报，1 分钟内算完", "论文"),
    ("2023-11-29", "GNoME", "220 万新晶体，约 800 年积累", "论文"),
    ("2023-07-28", "RT-2", "看图听令的机器人模型", "论文"),
    ("2023-12-06", "Gemini", "谷歌的多模态大模型", None),
    ("2023-12-14", "FunSearch", "在数学难题上找到新构造", "论文"),
    ("2024-01-17", "AlphaGeometry", "奥数几何 30 题做出 25 题", "论文"),
    ("2024-03-04", "Claude 3", "官方称多数常见评测领先", None),
    ("2024-05-08", "AlphaFold 3", "预测分子间的相互作用", None),
    ("2024-06-18", "英伟达", "市值登顶全球第一", "新闻"),
    ("2024-06-20", "Claude 3.5 Sonnet", "编程能力大幅提升", None),
    ("2024-06-25", "ESM3", "新荧光蛋白，约 5 亿年进化量", "论文"),
    ("2024-08-01", "欧盟 AI 法案", "正式生效", "新闻"),
    ("2024-12-20", "o3", "ARC-AGI 测试 87.5%", None),
    ("2024-12-26", "DeepSeek-V3", "训练算力约 558 万美元", None),
    ("2025-01-21", "星际之门", "5000 亿美元建 AI 算力", "新闻"),
    ("2025-02-19", "AI co-scientist", "多个 AI 一起提出科研假说", "论文"),
    ("2025-02-24", "Claude Code", "在终端里自己写代码", None),
    ("2025-03-25", "GPT-4o 画图", "吉卜力画风刷屏", None),
    ("2025-03-12", "AI Scientist-v2", "AI 写的论文过了研讨会评审", "论文"),
    ("2025-04-30", "DeepSeek-Prover-V2", "形式化证明通过率 88.9%", "论文"),
    ("2025-05-14", "AlphaEvolve", "改进 1969 年的矩阵乘法", None),
    ("2025-05-16", "Codex", "OpenAI 的云端编程智能体", None),
    ("2025-05-22", "Claude 4", "乐天实测：独立连续工作 7 小时", None),
    ("2025-06-25", "AlphaGenome", "一次读约百万个 DNA 碱基", "论文"),
    ("2025-07-09", "英伟达", "市值破 4 万亿美元", "新闻"),
    ("2025-07-17", "ChatGPT agent", "AI 助手开始替人办事", None),
    ("2025-08-07", "GPT-5", "快答和深度推理，自动切换", None),
    ("2025-08-26", "Nano Banana", "一句话改图刷屏", None),
    ("2025-09-17", "R1 登上《自然》", "推理阶段训练 29.4 万美元", "论文"),
    ("2025-10-06", "ChatGPT", "每周 8 亿用户", None),
    ("2025-10-29", "英伟达", "市值破 5 万亿美元", "新闻"),
    ("2025-11-18", "Gemini 3", "谷歌第三代，多模态再升级", None),
    ("2025-11-24", "Claude Opus 4.5", "任务长度超过 5 小时（METR）", None),
    ("2025-12-01", "DeepSeek-V3.2", "国产推理再进阶", None),
    ("2025-11-27", "DeepSeekMath-V2", "普特南 2024 测试 118/120", "论文"),
    ("2025-12-19", "Seed-Prover 1.5", "9 小时做出普特南 11 题", "论文"),
    ("2026-02-05", "Claude Opus 4.6", "首次支持百万 token 上下文", None),
    ("2026-02-11", "Aletheia", "自主解决 4 个 Erdős 问题", "论文"),
    ("2026-01-28", "AlphaGenome", "预测基因变异，登上《自然》", None),
    ("2026-04-16", "Claude Opus 4.7", "复杂编程和视觉加强", None),
    ("2026-04-23", "GPT-5.5", "编码、操作电脑、知识工作", None),
    ("2026-04-24", "DeepSeek-V4", "国产第四代", None),
    ("2026-05-28", "Claude Opus 4.8", "协作表现升级", None),
    ("2026-06-09", "Claude Fable 5", "同一底座，分两种开放权限", None),
    ("2026-06-09", "Embodied-R1.5", "开源具身模型，16 项领先", "论文"),
    ("2026-06-11", "MiniMax M3", "USAMO 2026 测试 36/42", "论文"),
    ("2026-07-09", "GPT-5.6", "主打编码、科学和网络安全", None),
    ("2026-07-16", "Kimi K3", "国产万亿参数旗舰", None),
    ("2026-07-21", "红皇后哥德尔机", "AI 和它的评委一起进化", "论文"),
    ("2026-07-24", "Claude Opus 5", "更低价格，接近 Fable 5", None),
    ("2026-07-28", "Claude Mythos", "改进对后量子签名 HAWK 的攻击", None),
    ("2026-07-28", "Claude Mythos", "改进对精简版 AES 的攻击", "论文"),
    ("2026-08-12", "Qwen3.8", "2.4 万亿参数，开放权重", None),
    ("2026-09-03", "GPT-6", "网络安全能力触及自家最高风险级", None),
    ("2026-09-22", "Claude Opus 5.5", "接近 Fable 5.1，成本更低", None),
    ("2026-09-29", "GPT-6.1", "接近 Astra，价格更低", None),
    ("2026-10-01", "BootLoops", "帮物理学家搭精确计算工具", "论文"),
    ("2026-10-13", "Gemini 4", "谷歌第四代旗舰", None),
    ("2026-11-21", "Lean FRO 验证", "黎曼猜想 1700 万行代码通过核验", "新闻"),
    ("2026-11-24", "Valiant 猜想", "Claude 独立撰写 70 页论文攻克 VP≠VNP", "论文"),
    ("2026-12-14", "Beal 猜想", "百万美元悬赏难题发布 Lean 4 证明", "论文"),
    ("2026-12-17", "《Science》年度第一", "AI 变革数学研究登顶年度科学突破", "新闻"),
    # Earlier model & seed flashes
    ("2023-04-05", "Segment Anything", "一键分出图里的任何物体", "论文"),
    ("2024-02-15", "Gemini 1.5 Pro", "一次能读 100 万 token", None),
    ("2024-05-13", "宇树 G1", "人形机器人 9.9 万元起", None),
    ("2024-09-19", "Qwen2.5", "国产开源模型家族", None),
    ("2025-04-29", "Qwen3", "开源模型也会「思考」", None),
    ("2025-05-28", "DeepSeek-R1-0528", "国产推理再升级", None),
    ("2025-06-25", "豆包 Seed1.6", "字节模型进阶", None),
    ("2025-07-11", "Kimi K2", "国产开源智能体模型", None),
    ("2025-08-21", "DeepSeek-V3.1", "快答、深思一键切换", None),
    ("2025-11-06", "Kimi K2 Thinking", "国产思考模型", None),
    ("2026-01-15", "Kimi K2.5", "多个助手并行办事", None),
    ("2026-01-22", "文心 5.0", "百度全模态大模型", None),
    ("2026-02-13", "宇树 UnifoLM", "人形机器人进工厂试装配", None),
    ("2026-02-14", "豆包 Seed2.0", "字节二代模型", None),
    ("2026-02-16", "Qwen3.5", "千问视觉推理", None),
    ("2026-02-17", "Claude Sonnet 4.6", "编程和操作电脑升级", None),
    ("2026-02-19", "Gemini 3.1 Pro", "谷歌推理升级", None),
    ("2026-02-26", "Nano Banana 2", "AI 绘图再升级", None),
    ("2026-03-25", "Lyria 3", "文字生成歌曲", None),
    ("2026-04-02", "Gemma 4", "谷歌开放模型", None),
    ("2026-04-09", "豆包全双工语音", "边听边说的语音模型", None),
    ("2026-04-14", "Gemini Robotics", "机器人学会读仪表", None),
    ("2026-04-20", "Kimi K2.6", "长程编程模型开放", None),
    ("2026-05-19", "Gemini 3.5 Flash", "谷歌主力模型进阶", None),
    ("2026-05-20", "宇树 G1", "听语音，实时生成动作", None),
    ("2026-05-25", "宇树 WVLA2.0", "干扰下整理杂乱会议室", None),
    ("2026-06-23", "豆包 Seed2.1", "字节智能体升级", None),
    ("2026-06-30", "Claude Sonnet 5", "规划、浏览器、终端工具", None),
    ("2026-06-30", "Gemini Omni Flash", "对话生成视频", None),
    ("2026-07-08", "GPT-Live-1", "边听边说的实时语音", None),
    ("2026-07-30", "Gemini Robotics ER 2", "机器人推理换代", None),
    ("2026-07-31", "Seedance 2.5", "字节视频创作升级", None),
    ("2026-08-05", "SeedRealtime", "实时看、听、说", None),
    ("2026-08-13", "DeepSeek-V4-Pro", "国产第四代正式版", None),
    ("2026-09-01", "Claude Fable 5.1", "长程编程与知识工作", None),
    ("2026-09-10", "DeepSeek-V4.1", "国产原生多模态", None),
    ("2026-09-15", "Gemini 3.8 Live", "语音对话时后台思考", None),
    ("2026-09-22", "GPT-6 Sol", "六代模型扩展", None),
    ("2026-09-28", "Claude Sonnet 5.5", "更快、任务成本更低", None),
    ("2026-10-06", "Nano Banana 2.1", "图里的文字更准", None),
    ("2026-10-07", "Claude Haiku 5.5", "轻量助手换代", None),
    ("2026-10-17", "DeepSeek-V4.1-Flash", "国产快版再精修", None),
    ("2024-07-18", "GPT-4o mini", "比 GPT-3.5 Turbo 便宜六成多", None),
    ("2024-07-23", "Llama 3.1", "4050 亿参数，开放权重", None),
    ("2024-08-01", "FLUX.1", "开源文生图模型", None),
    ("2024-08-27", "GameNGen", "实时生成《毁灭战士》", "论文"),
    ("2024-09-05", "AlphaProteo", "设计能结合靶点的新蛋白", "论文"),
    ("2024-11-25", "MCP", "AI 接各种工具的统一接口", None),
    ("2024-12-04", "Genie 2", "一张图生成可玩的 3D 世界", "论文"),
    ("2024-12-09", "Sora", "视频生成向公众开放", None),
    ("2024-12-11", "Gemini 2.0", "为智能体时代打造", None),
    ("2024-12-16", "Veo 2", "最高 4K 的视频生成", None),
    ("2018-03-27", "World Models", "让 AI 在自己的「梦」里学习", "论文"),
    ("2019-11-19", "MuZero", "不给规则，自学环境模型", "论文"),
    ("2020-10-22", "ViT", "图片切块，交给 Transformer", "论文"),
    ("2021-01-05", "CLIP", "图文一起学，看懂图片", "论文"),
    ("2022-04-28", "Flamingo", "看几个例子，就会看图说话", "论文"),
    ("2022-12-19", "DiT", "扩散模型换上 Transformer", "论文"),
    ("2023-04-17", "LLaVA", "开源的看图聊天模型", "论文"),
    ("2024-02-23", "Genie", "从视频里学会可玩的世界", "论文"),
    ("2024-10-31", "π0", "一个模型控制多种机器人", "论文"),
    ("2025-01-06", "NVIDIA Cosmos", "给机器人用的世界基础模型", None),
    ("2025-04-02", "DreamerV3", "从零在《我的世界》挖到钻石", None),
    ("2025-06-11", "V-JEPA 2", "看视频学出世界模型", "论文"),
    ("2025-09-29", "Claude Sonnet 4.5", "复杂任务连续专注 30 多小时", None),
    ("2023-08-30", "Swift 无人机", "竞速赢了人类世界冠军", "超越人类"),
    ("2024-06-06", "快手可灵", "国产视频生成，50 万人申请内测", None),
    ("2025-06-11", "字节 Seedance 1.0", "视频生成榜单双第一", None),
    ("2025-09-30", "Sora 2", "App 不到 5 天下载破百万", None),
    ("2026-02-05", "GPT-5.3-Codex", "官方：早期版本帮忙调试了自己", None),
    ("2022-09-21", "Whisper", "开源语音识别模型", None),
    ("2022-09-29", "Make-A-Video", "文字直接生成视频", "论文"),
    ("2022-09-29", "DreamFusion", "文字直接生成 3D 模型", "论文"),
    ("2022-10-05", "AlphaTensor", "发现更快的矩阵乘法算法", "论文"),
    ("2022-11-05", "Midjourney V4", "AI 画图再升级", None),
    ("1974-08-15", "Werbos", "论文里提出反向传播雏形", "论文"),
    ("1979-07-15", "BKG 9.8", "7 比 1 赢了世界冠军", "超越人类"),
    ("1980-04-15", "新认知机", "卷积网络的前身", "论文"),
    ("1982-04-15", "Hopfield 网络", "42 年后拿了诺贝尔奖", "论文"),
    ("1982-06-01", "第五代计算机", "日本启动智能计算机计划", "新闻"),
    ("1985-03-01", "玻尔兹曼机", "后来也写进了诺奖理由", "论文"),
    ("1989-05-01", "Q 学习", "强化学习的经典算法", "论文"),
    ("1989-12-01", "LeNet 读邮编", "卷积网络读懂手写数字", "论文"),
]

FL_LIFE = 3.0
FL_LIFE_FAST = 2.2
CD_FROM = 2017.45

TFs = (2017.45, "Transformer")
FLASH_SRC = {
    "Hopfield 网络": [(1943.95, "神经元模型")], "LeNet 读邮编": [(1980.29, "新认知机"), (1986.78, "反向传播")],
    "DQN": [(1989.33, "Q 学习"), (2012.75, "AlexNet")], "玻尔兹曼机": [(1982.29, "Hopfield 网络")],
    "GPT-1": [TFs], "GPT-2": [TFs, (2018.43, "GPT-1")], "LLaMA": [TFs], "Gemini": [TFs], "Claude 3": [TFs],
    "DALL·E 2": [(2015.2, "扩散模型"), (2021.01, "DALL·E")], "Midjourney": [(2015.2, "扩散模型")],
    "Midjourney V4": [(2015.2, "扩散模型")], "Make-A-Video": [(2015.2, "扩散模型")],
    "Sora": [(2024.124, "Sora")], "快手可灵": [(2022.965, "DiT")], "字节 Seedance 1.0": [(2022.965, "DiT")],
    "Sora 2": [(2024.124, "Sora")], "Seedance 2.5": [(2026.118, "Seedance 2.0")], "Veo 2": [(2015.2, "扩散模型")],
    "ViT": [TFs], "CLIP": [TFs], "Flamingo": [TFs, (2021.01, "CLIP")],
    "DiT": [TFs, (2015.2, "扩散模型")], "LLaVA": [(2021.01, "CLIP"), TFs], "Genie": [(2018.24, "World Models")],
    "Genie 2": [(2024.15, "Genie")], "π0": [(2023.57, "RT-2")], "NVIDIA Cosmos": [(2018.24, "World Models")],
    "DreamerV3": [(2018.24, "World Models")], "V-JEPA 2": [(2018.24, "World Models")],
    "MuZero": [(2017.79, "AlphaGo Zero")], "GPT-4o 画图": [(2024.36, "GPT-4o")],
    "AlphaFold 3": [(2020.91, "AlphaFold 2")], "ESM3": [TFs], "DeepSeek-V3": [TFs], "o3": [(2024.70, "o1")],
    "Codex": [(2021.49, "GitHub Copilot")], "Claude Code": [(2021.49, "GitHub Copilot")],
    "AlphaEvolve": [(2023.95, "FunSearch")], "R1 登上《自然》": [(2025.05, "DeepSeek-R1")],
    "DeepSeekMath-V2": [(2025.05, "DeepSeek-R1")], "GPT-5": [(2024.36, "GPT-4o"), (2024.70, "o1")],
    "AlphaGeometry": [TFs], "RT-2": [TFs], "威尔·史密斯吃面": [(2015.2, "扩散模型")],
    "Claude 3.5 Sonnet": [(2024.17, "Claude 3")],
    "Valiant 猜想": [(2026.819, "推翻 ETH")],
    "Beal 猜想": [(2026.947, "十二月连发")],
}

KEEP = [
    (1950.8, "图灵测试"), (1956.6, "达特茅斯会议"), (1958.55, "感知机"), (1975.0, "第一次寒冬"),
    (1986.78, "反向传播"), (1987.2, "第二次寒冬"), (1997.37, "深蓝"), (2012.75, "AlexNet"),
    (2016.2, "AlphaGo"), (2017.45, "Transformer"), (2020.41, "GPT-3"), (2022.915, "ChatGPT"),
    (2023.2, "GPT-4"), (2024.36, "GPT-4o"), (2024.70, "o1"), (2025.05, "DeepSeek-R1"),
    (2025.38, "AI 视频"), (2025.55, "奥数金牌"), (2025.88, "编程智能体"), (2026.173, "GPT-5.4"),
    (2026.385, "Erdős"), (2026.69, "Navier–Stokes"), (2026.886, "黎曼猜想"), (2026.966, "BSD 猜想"),
]

LANDMARKS = [
    (1943.95, "1943", "神经元模型"), (1950.8, "1950", "图灵测试"), (1956.6, "1956", "达特茅斯会议"),
    (1958.55, "1958", "感知机"), (1975.5, "1974", "第一次寒冬"), (1986.78, "1986", "反向传播"),
    (1989.0, "1987", "第二次寒冬"), (1997.37, "1997", "深蓝"), (2012.75, "2012", "AlexNet"),
    (2016.2, "2016", "AlphaGo"), (2017.45, "2017", "Transformer"), (2020.41, "2020", "GPT-3"),
    (2022.915, "2022.11", "ChatGPT"), (2023.2, "2023.03", "GPT-4"), (2024.70, "2024.09", "o1"),
    (2025.05, "2025.01", "DeepSeek-R1"), (2025.55, "2025.07", "奥数金牌"),
    (2026.385, "05.20", "Erdős"), (2026.69, "09.08", "Navier–Stokes"),
    (2026.886, "11.20", "黎曼猜想"), (2026.966, "12.19", "BSD 猜想"),
    (STORY_END, STORY_END_DATE.strftime("%m.%d"), "最新"),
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
    ts = np.linspace(0.0, DURATION + 10.0, max(10000, int(DURATION * 200) + 1))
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
