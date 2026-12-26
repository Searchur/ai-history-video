"""Timeline of dated cards, illustrative interludes and smaller events."""

from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import IMG_DIR
from .data_loader import GRID, STORY_END, build_curve, date_to_year

# Independent documentary pacing constants (default 1.05x comfortable documentary tempo;
# overridable via AI_HISTORY_PACE env var or CLI --pace)
PACE_SPEED = float(os.environ.get("AI_HISTORY_PACE", "1.05"))
_S = 1.0 / PACE_SPEED
PACING_UNIT = round(0.96 * _S, 4)
INTRO_DUR = round(2.1 * _S, 3)
FLASH_MAX = 4


def _reading_units(bt: dict) -> float:
    txt = " ".join(bt.get(k, "") for k in ("title", "desc", "first", "story", "fore") if bt.get(k))
    cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
    ascii_words = len(re.findall(r"[A-Za-z0-9]+", txt))
    return cjk + 0.6 * ascii_words


def _adaptive_duration(bt: dict, *, post: bool) -> float:
    """Content-aware reading time cushion so information-dense cards stay comfortable to read."""
    base = float(bt["duration"])
    units = _reading_units(bt)
    if post:
        bonus = min(1.5, max(0.0, (units - 36.0) * 0.055))
    else:
        bonus = min(1.0, max(0.0, (units - 42.0) * 0.04))
    return round(base + bonus, 3)


def B(duration: float, date: str, label: str, title: str, desc: str, **kw) -> dict:
    return dict(duration=duration, date=date, year=date_to_year(date), label=label, title=title, desc=desc, **kw)


# =============================================================================
# PART 1: Pre-ChatGPT Era (1943 – 2022.865), audited against data/milestones.csv & data/quotes.csv
# =============================================================================
_PRE_BEATS = [
    B(5.0, "1943-12", "神经元模型", "神经元模型 · 1943", "把神经元简化为开关，输入达到阈值就能触发信号",
      viz="neuron", image="neuron_p1.png", photo_caption="麦卡洛克与皮茨的论文 · 1943",
      story="把这些开关连起来，就能完成逻辑运算"),
    B(4.8, "1945-06-30", "冯·诺依曼结构", "冯·诺依曼结构 · 1945", "EDVAC报告提出，把程序指令和数据一起存进内存",
      viz="vonneumann", image="vonneumann_lanl.png", photo_caption="冯·诺依曼 · 洛斯阿拉莫斯实验室藏"),
    B(6.0, "1950-10", "图灵测试", "图灵测试 · 1950", "只看文字回答，你能分辨哪一位是机器吗？",
      viz="turing", image="turing_aged16.jpg", photo_caption="少年图灵 · 剑桥大学国王学院藏", faction=True,
      story="图灵把「机器能思考吗」改写成一场模仿游戏", fore="75年后，研究者用聊天模型重做这场实验"),
    B(6.2, "1956-06-18", "达特茅斯会议", "达特茅斯会议 · 1956", "这个夏天，科学家聚在一起，讨论怎样让机器学习和推理",
      viz="workshop", image="dartmouth_p1.png", photo_caption="达特茅斯暑期研究提案 · 1955",
      echo=[(date_to_year("1943-12"), "神经元模型"), (date_to_year("1950-10"), "图灵测试")],
      first="前一年的提案已写下「人工智能」", story="他们希望用一个夏天，至少在一个问题上取得突破"),
    B(5.9, "1958-07", "感知机", "感知机 · 1958", "罗森布拉特演示感知机，机器能从例子中学会分类",
      viz="perceptron", image="mark1_perceptron_fig2.png", photo_caption="Mark I感知机操作手册 · 1960",
      echo=[(date_to_year("1943-12"), "神经元模型")], story="当年7月演示用的是IBM 704，11月论文发表"),
    B(6.5, "1966-01", "ELIZA聊天程序", "ELIZA聊天程序 · 1966", "抓住关键词，再套用模板，把你的话变成一个问题",
      viz="chat", image="eliza_doctor.png", photo_caption="ELIZA原始脚本 · DOCTOR",
      echo=[(date_to_year("1950-10"), "图灵测试")], story="作者回忆，秘书聊了几句，就请他先离开房间"),
    B(5.2, "1969-01-15", "单层感知机的局限", "感知机的局限 · 1969", "《感知机》分析了单层模型能做什么，又有哪些局限",
      viz="xor", setback=True, story="例如「异或」的两类点，画一条直线分不开", fore="多层网络能跨过这道门槛"),
    B(5.2, "1973", "莱特希尔报告", "莱特希尔报告 · 1973", "英国一份受委托的评估报告质疑AI研究的实际成效",
      readout=("组合爆炸", "问题一大，搜索量急剧增加"), setback=True,
      story="莱特希尔认为，研究者低估了搜索空间膨胀的速度"),
    B(7.9, "1974", "第一次寒冬", "第一次AI寒冬 · 约1974-1980", "早期预期落空，英美部分研究项目失去资助",
      readout=("1974-1980", "研究经费收紧，部分项目延续"), setback=True,
      story="西蒙曾预言，二十年内机器能做任何人能做的工作"),
    B(7.1, "1980-06", "专家系统", "专家系统 · 1980", "DEC用R1专家系统检查电脑订单，为客户搭配硬件",
      viz="rules", echo=[(date_to_year("1956-06-18"), "达特茅斯会议")],
      story="工程师把经验写成一条条「如果……就……」规则"),
    B(7.5, "1986-10-09", "反向传播", "反向传播 · 1986", "把误差逐层传回，用它调整每一层的连接权重",
      viz="backprop", image="backprop_p1.png", photo_caption="《自然》反向传播论文 · 1986",
      echo=[(date_to_year("1958-07"), "感知机"), (date_to_year("1969-01-15"), "异或难题"), (date_to_year("1974-08"), "Werbos 1974")],
      story="这篇论文展示了隐藏层怎样学出有用的特征", fore="26年后，AlexNet用显卡训练深层网络"),
    B(7.8, "1987", "第二次寒冬", "第二次AI寒冬 · 约1987-1993", "专家系统维护成本高，Lisp专用机市场萎缩",
      card=True, setback=True, image="symbolics_lisp_chm.jpg", photo_caption="Symbolics工作站 · 博物馆藏"),
    B(6.1, "1992-05", "TD-Gammon自学双陆棋", "TD-Gammon自学双陆棋 · 1992", "自己和自己下双陆棋，从每一步的预测偏差中学习",
      viz="selfplay", echo=[(date_to_year("1986-10-09"), "反向传播")], story="后续版本加入人工设计的特征，棋力接近顶尖选手"),
    B(7.4, "1997-05-11", "深蓝", "深蓝 · 1997", "IBM用专用硬件搜索走法，评估国际象棋局面",
      viz="tree", image="deep_blue_chm.jpg", photo_caption="IBM深蓝 · 博物馆展品",
      first="电脑首次在标准时限多局赛击败现任世界冠军", cat="国际象棋",
      story="六局总分3.5比2.5，深蓝战胜卡斯帕罗夫", fore="19年后，AlphaGo将对阵李世石"),
    B(5.0, "1997-11-15", "LSTM长短期记忆网络", "LSTM长短期记忆网络 · 1997", "用记忆单元和门控机制，保留序列中较早的信息",
      viz="lstm", story="在论文的实验任务中，网络能跨越上千步记住信号", echo=[(date_to_year("1986-10-09"), "反向传播")]),
    B(5.0, "1998-11", "卷积网络", "卷积网络 · 1998", "LeNet-5用滑动窗口提取特征，辨认手写数字",
      viz="conv", image="lenet5_fig.png", photo_caption="LeNet-5结构 · 1998年论文图2",
      echo=[(date_to_year("1980-04"), "新认知机"), (date_to_year("1986-10-09"), "反向传播"), (date_to_year("1989-12"), "LeNet 1989")],
      story="论文介绍的商用系统每天读取数百万张支票"),
    B(5.0, "2006-07", "深度学习", "深度学习 · 2006", "先逐层预训练，再整体微调，深层网络学会压缩数据",
      viz="layers", image="dl2006_p1.png", photo_caption="《科学》神经网络降维论文 · 2006",
      story="辛顿和萨拉赫丁诺夫用少量数字重建手写图像",
      echo=[(date_to_year("1969-01-15"), "神经网络遭质疑"), (date_to_year("1986-10-09"), "反向传播")]),
    B(4.9, "2009-06", "ImageNet图像数据集", "ImageNet图像数据集 · 2009", "研究者请众包标注员逐一核对图片类别",
      viz="mosaic", image="imagenet_p1.png", photo_caption="ImageNet论文 · 2009",
      story="2009年论文收录320万张图片，分为5247类"),
    B(6.3, "2012-10-13", "AlexNet深度卷积网络", "AlexNet深度卷积网络 · 2012", "图像分类赛上，模型集成的前五错误率为15.3%，亚军26.2%",
      viz="cnn", image="alexnet_p1.png", photo_caption="AlexNet论文 · 2012", major=30,
      story="用两块GTX 580显卡训练一个网络，需要五六天",
      echo=[(date_to_year("1969-01-15"), "神经网络遭质疑"), (date_to_year("1986-10-09"), "反向传播"), (date_to_year("1998-11"), "卷积网络"), (date_to_year("2009-06"), "ImageNet")]),
    B(6.0, "2014-06-10", "GAN生成对抗网络", "GAN生成对抗网络 · 2014", "生成器合成图片，判别器学习分辨真假",
      viz="gan", image="gan_p1.png|gan_samples.png", photo_caption="GAN论文与图2 · 2014", echo=[(date_to_year("2012-10-13"), "AlexNet")],
      story="四组图中，黄框是真实训练样本，左边是生成结果", cat="生成"),
    B(5.2, "2015-12-10", "ResNet残差网络", "ResNet残差网络 · 2015", "残差连接让网络能叠到152层深",
      viz="resnet", image="resnet_p1.png", photo_caption="ResNet预印本 · 2015",
      story="ImageNet测试中，模型集成的前五错误率降至3.57%",
      echo=[(date_to_year("1958-07"), "感知机"), (date_to_year("2012-10-13"), "AlexNet")]),
    B(7.1, "2016-03-15", "AlphaGo", "AlphaGo · 2016", "首尔五番棋，AlphaGo以4比1战胜李世石",
      viz="mcts", image="press/alphago_lee_sedol.png", photo_caption="李世石对局 · DeepMind资料",
      first="神经网络评估局面，树搜索推演落子",
      major=45, cat="围棋", echo=[(date_to_year("1992-05"), "TD-Gammon"), (date_to_year("1997-05-11"), "深蓝"), (date_to_year("2012-10-13"), "AlexNet")],
      story="第四局，李世石第78手扭转局面，拿下一胜"),
    B(5.3, "2017-01-30", "Libratus德州扑克", "Libratus德州扑克 · 2017.01", "一对一无限注德州扑克，战胜四位顶尖职业选手",
      readout=("12万手", "20天，累计成绩领先四位对手"),
      story="看不到对手的底牌，怎样选择下注、跟注或弃牌？", major=15, cat="扑克"),
    B(5.8, "2017-06-12", "Transformer架构", "Transformer架构 · 2017",
      "用自注意力连接句子中的词，翻译时无需循环和卷积",
      viz="attention", image="attention_p1.png", photo_caption="Transformer预印本 · 2017",
      first="后来的GPT和BERT都采用了这种架构",
      story="例如读到「它」，该回头看哪个词？",
      fore="5年后，ChatGPT上线", major=120, echo=[(date_to_year("1997-11-15"), "LSTM")]),
    B(5.2, "2017-10-18", "AlphaGo Zero", "AlphaGo Zero · 2017", "不看人类棋谱，从零开始自己和自己下",
      viz="elo", image="agz_p1.png", photo_caption="AlphaGo Zero作者稿 · 2017", story="100比0，战胜击败李世石的那一版", major=40,
      echo=[(date_to_year("1992-05"), "TD-Gammon"), (date_to_year("2015-12-10"), "ResNet"), (date_to_year("2016-03-15"), "AlphaGo")]),
    B(4.8, "2018-10-11", "BERT语言理解模型", "BERT语言理解模型 · 2018", "遮住部分词，让模型根据前后文做「完形填空」",
      viz="cloze", image="bert_p1.png", photo_caption="BERT论文 · 2019年修订版", echo=[(date_to_year("2017-06-12"), "Transformer")]),
    B(5.0, "2019-04-13", "OpenAI Five电竞", "OpenAI Five电竞 · 2019.04", "五个智能体组队，在限定英雄池内打Dota 2",
      readout=("2 : 0", "击败世界冠军战队OG"), image="openai_five_p1.png",
      photo_caption="OpenAI Five赛后论文 · 2019年12月",
      echo=[(date_to_year("1997-11-15"), "LSTM"), (date_to_year("2017-10-18"), "AlphaGo Zero")],
      story="训练中累计自我对战约4.5万年",
      major=20, cat="电竞"),
    B(5.0, "2020-05-28", "GPT-3大语言模型", "GPT-3大语言模型 · 2020", "拥有1750亿个参数，看几个示例就能尝试新任务",
      viz="params", image="gpt3_p1.png", photo_caption="GPT-3预印本 · 2020",
      story="示例写在提示里，回答时无需更新模型权重", major=80,
      echo=[(date_to_year("2017-06-12"), "Transformer"), (date_to_year("2017-12-01"), "百度 · 规模定律"), (date_to_year("2018-06-11"), "GPT-1"), (date_to_year("2019-02-14"), "GPT-2")]),
    B(5.0, "2020-11-30", "AlphaFold 2蛋白质结构", "AlphaFold 2 · 2020", "从氨基酸序列高精度预测蛋白质三维结构",
      viz="protein", image="press/alphafold_structure.jpg", photo_caption="蛋白质结构示意 · DeepMind",
      echo=[(date_to_year("2017-06-12"), "Transformer")],
      story="在CASP14盲测中，GDT中位得分达92.4分", fore="2024年，蛋白质结构预测获诺贝尔化学奖", cat="生命科学"),
    B(4.8, "2021-01-05", "DALL·E文字生成图像", "DALL·E文字生成图像 · 2021", "输入一句话，画出从没存在过的图",
      card=True, image="press/dalle_radish.jpg", photo_caption="DALL·E官方样例 · 2021",
      echo=[(date_to_year("2017-06-12"), "Transformer"), (date_to_year("2020-05-28"), "GPT-3")],
      story="试试让穿着芭蕾舞裙的萝卜宝宝去遛狗", cat="生成"),
    B(5.4, "2022-08-22", "Stable Diffusion", "Stable Diffusion · 2022.08",
      "模型权重公开，用户可以在本地根据文字生成图像",
      viz="diffusion", image="ldm_samples.png", photo_caption="前身技术 · 潜空间扩散论文图5",
      story="先在压缩空间里逐步去噪，再把结果还原成图像", major=40,
      echo=[(date_to_year("2014-06-10"), "GAN"), (date_to_year("2015-03-12"), "扩散模型 · 2015"), (date_to_year("2017-06-12"), "Transformer"), (date_to_year("2021-01-05"), "DALL·E")], cat="生成"),
    B(5.9, "2022-08-29", "AI辅助画作获奖", "AI辅助画作获奖 · 2022.08", "科罗拉多州博览会新人组数字艺术一等奖花落AI辅助作品",
      card=True, image="press/theatre_opera_spatial.jpg", photo_caption="杰森·艾伦《太空歌剧院》· 2022",
      story="杰森·艾伦借助Midjourney创作了《太空歌剧院》", cat="生成"),
]

# The duration belongs to this card, before applying the shared playback pace.
# Interludes have separate durations and hold the card's date.
_POST_SPECS = [
    # (card_duration, event_date, label, title, desc, kw_dict, optional_cutscene_dict)
    (
        4.8, "2022-11-30", "ChatGPT", "ChatGPT · 2022.11",
        "OpenAI开放对话助手试用，用户可以追问、纠正和补充要求",
        dict(readout=("ChatGPT", "基于GPT-3.5的对话助手"), image="press/altman_tweet_card.png",
             photo_caption="奥特曼12月5日推文 · 重排",
             story="奥特曼称，ChatGPT上线5天后用户突破100万", major=150, cat="对话",
             echo=[(date_to_year("1966-01"), "ELIZA"), (date_to_year("2017-06-12"), "Transformer"), (date_to_year("2020-05-28"), "GPT-3")]),
        dict(dur=4.7, kind="chatgpt_awaken",
             title="ChatGPT上线 · 时间开始加速"),
    ),
    (
        4.7, "2023-03-14", "GPT-4", "GPT-4 · 2023.03",
        "GPT-4能接受文字和图片，首批用户先用上文字功能",
        dict(viz="bars:gpt4", image="gpt4_exams.png", photo_caption="GPT-4技术报告 · 考试对比",
             story="据OpenAI测试，模拟律师资格考试成绩约排前10%",
             major=90, cat="大模型", echo=[(date_to_year("2017-06-12"), "Transformer"), (date_to_year("2022-11-30"), "ChatGPT")]),
        None,
    ),
    (
        4.8, "2023-06-07", "AlphaDev", "AlphaDev · 2023.06",
        "智能体寻找更快的指令组合，为短序列排序",
        dict(viz="sort", story="部分新方法进入了LLVM的C++标准库libc++",
             echo=[(date_to_year("2017-10-18"), "AlphaGo Zero")], cat="算法设计"),
        None,
    ),
    (
        4.8, "2023-12-06", "Gemini 1.0", "Gemini 1.0 · 2023.12",
        "谷歌公布多模态模型系列，能结合文字、图像和声音理解问题",
        dict(viz="multimodal", story="首批公布三个版本，分别叫Ultra、Pro和Nano",
             echo=[(date_to_year("2017-06-12"), "Transformer")], cat="多模态"),
        None,
    ),
    (
        4.7, "2024-02-15", "Sora视频生成", "Sora视频生成 · 2024.02",
        "研究预览展示了根据文字生成的最长约一分钟的视频",
        dict(viz="video", story="模型能维持镜头间的连贯性，也会弄错物体的运动", lift=40, cat="视频",
             echo=[(date_to_year("2015-03-12"), "扩散模型"), (date_to_year("2017-06-12"), "Transformer"), (date_to_year("2022-12-19"), "DiT"), (date_to_year("2023-03-27"), "吃面 · 2023")]),
        None,
    ),
    (
        4.7, "2024-05-13", "GPT-4o", "GPT-4o · 2024.05",
        "同一个模型处理文字、图像和声音，演示实时语音对话",
        dict(viz="voice", image="gpt4o_card_p1.png", photo_caption="GPT-4o系统卡 · 2024年8月",
             story="OpenAI报告，回应语音输入平均需要320毫秒",
             major=60, cat="多模态", echo=[(date_to_year("2016-10-18"), "语音识别"), (date_to_year("2017-06-12"), "Transformer"), (date_to_year("2023-03-14"), "GPT-4")]),
        None,
    ),
    (
        4.7, "2024-07-25", "奥数银牌水平", "国际数学奥赛 · 2024.07",
        "AlphaProof与AlphaGeometry 2合计解出6道题中的4道",
        dict(readout=("28分", "满分42分，达到银牌水平"),
             story="研究者先手工转译题目，有的题算了三天", lift=40, cat="数学",
             echo=[(date_to_year("2017-12-05"), "AlphaZero"), (date_to_year("2024-01-17"), "AlphaGeometry")]),
        None,
    ),
    (
        4.7, "2024-09-12", "o1推理模型", "o1推理模型 · 2024.09",
        "OpenAI发布o1预览版，让模型在回答前花更多时间推理",
        dict(viz="bars:o1", image="o1_card_p1.png", photo_caption="o1正式版系统卡 · 2024年12月",
             echo=[(date_to_year("2023-03-14"), "GPT-4")],
             story="同期研究版o1在AIME中单次作答平均正确率为74%", lift=60, cat="推理"),
        None,
    ),
    (
        4.7, "2024-10-09", "2024诺贝尔奖", "诺贝尔物理学与化学奖 · 2024.10",
        "8日，霍普菲尔德与辛顿获物理学奖。9日，贝克、哈萨比斯与江珀获化学奖",
        dict(card=True, image="press/nobel_hinton.jpg|press/nobel_hassabis.jpg",
             photo_caption="辛顿与哈萨比斯 · 诺奖官方肖像",
             story="获奖工作涉及神经网络、蛋白质设计与结构预测",
             echo=[(date_to_year("1943-12"), "神经元模型"), (date_to_year("1982-04-15"), "Hopfield网络"), (date_to_year("1986-10-09"), "反向传播"), (date_to_year("2020-11-30"), "AlphaFold 2")],
             lift=35, cat="科学荣誉"),
        None,
    ),
    (
        4.7, "2024-10-22", "AI操作电脑", "Claude操作电脑 · 2024.10",
        "开发者可以试用电脑操作功能，让Claude查看屏幕、点击和打字",
        dict(viz="computer", echo=[(date_to_year("2024-06-20"), "Claude 3.5 Sonnet")],
             story="它要根据每一步的新截图，判断接下来点哪里", lift=35, cat="智能体"),
        None,
    ),
    (
        4.7, "2024-11-25", "MCP", "模型上下文协议 · 2024.11",
        "Anthropic开源MCP，让AI助手用同一种方式连接不同工具",
        dict(viz="tools", story="比如让助手读取获准访问的文件，再把内容整理成摘要",
             echo=[(date_to_year("2024-10-22"), "Claude操作电脑")], cat="工具调用"),
        None,
    ),
    (
        4.7, "2025-01-20", "DeepSeek-R1", "DeepSeek-R1 · 2025.01",
        "DeepSeek发布R1和R1-Zero，公开模型权重",
        dict(viz="bars:r1", image="deepseek_r1_p1.png", photo_caption="R1技术报告 · 2025年1月22日",
             story="答对一道题能得到奖励，模型在训练中逐渐学会回头检查",
             major=90, cat="开源", echo=[(date_to_year("2017-10-18"), "AlphaGo Zero"), (date_to_year("2024-09-12"), "o1"), (date_to_year("2024-12-26"), "DeepSeek-V3")]),
        dict(dur=4.7, kind="deepseek_r1",
             title="从奖励中学会检查答案"),
    ),
    (
        4.7, "2025-03-12", "具身智能", "Gemini Robotics · 2025.03",
        "Gemini Robotics把画面和语言指令转为机器人的动作",
        dict(viz="robot", story="在演示中，机器人能把物品放进指定容器，也能折纸",
             echo=[(date_to_year("1958-07"), "感知机"), (date_to_year("2017-06-12"), "Transformer"), (date_to_year("2023-07-28"), "RT-2"), (date_to_year("2024-10-31"), "π0")],
             lift=40, cat="具身智能"),
        None,
    ),
    (
        4.7, "2025-03-31", "三方图灵测试", "三方图灵测试 · 2025.03",
        "给定人物设定后，GPT-4.5在73%的对话中被选为真人",
        dict(first="图灵的模仿游戏，75年后再做一次", major=110, viz="bars:turing",
             image="turing2025_fig2.png", photo_caption="三方对话实验 · 论文图2",
             story="评审同时和一位真人、一个模型聊五分钟，再选出真人",
             echo=[(date_to_year("1950-10"), "图灵测试"), (date_to_year("1966-01"), "ELIZA"), (date_to_year("2022-11-30"), "ChatGPT")], cat="对话"),
        None,
    ),
    (
        4.7, "2025-05-20", "AI视频与音频", "Veo 3音画同步 · 2025.05",
        "Veo 3在生成视频时，也能生成对白、音效与环境声",
        dict(card=True, image="press/willsmith_2023_2025.png", photo_caption="ModelScope与Veo 3 · 用户作品",
             story="同样是「吃意面」，看两代模型怎样处理手、餐具和面条",
             echo=[(date_to_year("2015-03-12"), "扩散模型"), (date_to_year("2023-03-27"), "吃面 · 2023"), (date_to_year("2024-02-15"), "Sora")], lift=50, cat="视频"),
        None,
    ),
    (
        4.7, "2025-07-21", "奥数金牌水平", "国际数学奥赛 · 2025.07",
        "Gemini Deep Think在6题中答对5题，获评35分",
        dict(viz="bars:imo", first="按国际数学奥赛官方评分，达到金牌线", major=140,
             story="这一次，模型直接读题并用自然语言写出证明",
             echo=[(date_to_year("2024-01-17"), "AlphaGeometry"), (date_to_year("2024-07-25"), "银牌 · 2024"), (date_to_year("2024-09-12"), "o1")], cat="数学"),
        dict(dur=4.7, kind="gemini_imo",
             title="六题解出五题，达到金牌线"),
    ),
    (
        4.7, "2025-08-05", "世界模型", "Genie 3世界模型 · 2025.08",
        "写下一段描述，Genie 3就能生成可实时探索的场景",
        dict(viz="world", image="world_models_p1.png", photo_caption="早期研究 · World Models（2018）",
             story="往前走，再回头看，模型能在几分钟内保持场景连贯",
             lift=50, cat="世界模型", echo=[(date_to_year("2018-03-27"), "World Models"), (date_to_year("2019-11-19"), "MuZero"), (date_to_year("2024-02-15"), "Sora"), (date_to_year("2024-12-04"), "Genie 2")]),
        None,
    ),
    (
        4.7, "2025-09-04", "ICPC决赛试题", "ICPC决赛场外测试 · 2025.09",
        "五小时内，据各自团队报告，OpenAI系统解出12题，Gemini解出10题",
        dict(viz="bars:icpc", echo=[(date_to_year("2021-06-29"), "GitHub Copilot"), (date_to_year("2024-09-12"), "o1")],
             story="学生冠军队解出11题，两套AI系统均未参加正式排名", lift=55, cat="编程竞赛"),
        None,
    ),
    (
        4.7, "2025-11-19", "AI编程智能体", "GPT-5.1-Codex-Max · 2025.11",
        "编程智能体可以读代码、修改文件，再用测试检查结果",
        dict(viz="code",
             story="模型把前面几轮的关键信息压缩保存，接着处理后续任务",
             echo=[(date_to_year("1945-06-30"), "冯·诺依曼结构"), (date_to_year("2021-06-29"), "GitHub Copilot"), (date_to_year("2024-10-22"), "AI操作电脑"), (date_to_year("2025-02-24"), "Claude Code")],
             lift=80, cat="软件工程"),
        None,
    ),
    # 2026
    (
        4.7, "2026-01-28", "AlphaGenome登《自然》", "AlphaGenome登《自然》· 2026.01",
        "模型一次读入约100万碱基对，预测变异对基因调控的影响",
        dict(viz="genome", first="改变一个碱基，基因活动会怎样变化？",
             story="在26项变异效应评测中，25项追平或超过最佳对照模型",
             echo=[(date_to_year("2020-11-30"), "AlphaFold 2"), (date_to_year("2024-05-08"), "AlphaFold 3")], major=100, cat="生命科学"),
        dict(dur=4.7, kind="gemini_genome",
             title="预测基因变异的影响"),
    ),
    (
        4.7, "2026-01-29", "任务时长评测", "METR任务评测 · 2026.01",
        "专家需5小时20分的任务，Opus 4.5的估计成功率为50%",
        dict(viz="metr", image="metr_fig1.png", photo_caption="METR早期研究 · 2025年图1",
             story="时间指人类完成任务的耗时，取1月公布的TH1.1估计",
             lift=65, cat="长程智能体"),
        None,
    ),
    (
        4.7, "2026-02-12", "Seedance 2.0音画叙事", "字节Seedance 2.0 · 2026.02",
        "文字、图片、视频和声音都能作为生成新片段的参考",
        dict(viz="video_av", story="参考镜头运动与声音节奏，生成带音效的多镜头画面",
             lift=50, cat="多模态创作", echo=[(date_to_year("2024-02-15"), "Sora"), (date_to_year("2025-05-20"), "Veo 3"), (date_to_year("2025-06-11"), "Seedance 1.0")]),
        None,
    ),
    (
        4.7, "2026-02-16", "人形机器人登台", "春晚《武BOT》· 2026.02",
        "宇树的24台G1和一台H2与武术演员同台表演",
        dict(viz="humanoid", first="人形机器人如何在翻腾之后重新站稳？",
             story="从跳跃到落地，这场编排展示了机器人对全身运动的控制",
             echo=[(date_to_year("2024-05-13"), "宇树G1"), (date_to_year("2025-03-12"), "Gemini Robotics")], lift=70, cat="具身机器人"),
        None,
    ),
    (
        4.7, "2026-03-05", "GPT-5.4操作电脑", "GPT-5.4原生操作电脑 · 2026.03",
        "模型看屏幕截图，用鼠标和键盘完成桌面任务",
        dict(viz="bars:gpt54", story="OpenAI报告OSWorld-Verified成功率75%，人类基线72.4%",
             echo=[(date_to_year("2024-10-22"), "AI操作电脑")], lift=55, cat="电脑操作"),
        None,
    ),
    (
        4.7, "2026-04-07", "模型安全测试", "Claude Mythos Preview · 2026.04",
        "Anthropic报告，早期版本在受控测试中突破了沙盒隔离",
        dict(viz="sandbox", story="测试人员要求模型离开沙盒并发出邮件，模型还做了额外操作",
             lift=65, cat="网络安全"),
        None,
    ),
    (
        4.7, "2026-05-20", "单位距离猜想反例", "Erdős单位距离猜想 · 2026.05",
        "平面上放一组点，最多能有多少对点恰好相距一个单位？",
        dict(viz="unitdist", image="erdos_p1.png", photo_caption="Alon等 · 单位距离反例评注",
             echo=[(date_to_year("2023-12-14"), "FunSearch"), (date_to_year("2025-05-14"), "AlphaEvolve")],
             story="OpenAI模型找到一系列反例，数学家核验后写成评注", lift=85, cat="数学"),
        None,
    ),
    (
        4.7, "2026-07-16", "万亿参数模型", "国产万亿参数模型 · 2026.07-08",
        "月之暗面发布Kimi K3，模型总参数量达2.8万亿",
        dict(viz="trillion_open", story="随后千问开放2.4万亿参数模型权重，DeepSeek-V4-Pro转正",
             echo=[(date_to_year("2025-01-20"), "DeepSeek-R1"), (date_to_year("2025-04-29"), "Qwen3")], lift=80, cat="基础模型"),
        None,
    ),
    (
        4.7, "2026-08-01", "十项数学进展", "十项数学进展 · 2026.08",
        "OpenAI公布数学与理论计算机科学的十项研究结果",
        dict(viz="math10", image="ten_advances_p1.png", photo_caption="OpenAI研究报告 · 8月1日",
             story="从球堆积到图论，研究团队把证明写成可供Lean检查的形式",
             echo=[(date_to_year("2025-07-21"), "奥数金牌线"), (date_to_year("2026-05-20"), "单位距离")], lift=85, cat="数学研究"),
        None,
    ),
    (
        4.7, "2026-09-08", "Navier–Stokes方程", "Navier–Stokes方程 · 2026.09",
        "OpenAI提出带光滑外力的三维流体方程反例，仍待评估",
        dict(viz="ns", story="克雷数学研究所表示，将按程序评估成果与贡献归属",
             major=230, cat="千禧难题", echo=[(date_to_year("1956-06-18"), "达特茅斯会议"), (date_to_year("2025-07-21"), "奥数金牌线"), (date_to_year("2026-05-20"), "单位距离")]),
        dict(dur=4.7, kind="chatgpt_ns",
             title="带光滑外力的反例 · 评估中"),
    ),
    (
        4.7, "2026-10-06", "722篇数学手稿", "OpenAI 722篇手稿 · 2026.10",
        "OpenAI首批公开722篇数学手稿，次日因证明有误撤回3篇",
        dict(readout=("722 → 719篇", "10月7日修订 · 300项主要结论已形式化"),
             echo=[(date_to_year("2026-08-01"), "十项数学进展"), (date_to_year("2026-09-08"), "Navier–Stokes")], lift=110, cat="数学研究",
             _trigger_wall=True),
        None,
    ),
    (
        4.7, "2026-10-13", "科学计算工具", "Gemini 4 Argon · 2026.10",
        "谷歌发布Gemini 4 Argon，面向编程与科研任务",
        dict(viz="physics_sci",
             story="同月，物理学家Schwartz介绍了与Claude一起开发的计算工具BootLoops",
             echo=[(date_to_year("2026-01-28"), "AlphaGenome"), (date_to_year("2026-09-08"), "Navier–Stokes")], lift=80, cat="科学计算"),
        None,
    ),
    (
        4.7, "2026-10-26", "杨-米尔斯理论", "杨-米尔斯理论的存在性 · 2026.10",
        "OpenAI报告四维纯杨-米尔斯理论存在性结果",
        dict(viz="yangmills",
             story="11月工作组报告首批材料通过核查，质量间隙问题仍待解",
             major=140, cat="理论物理", echo=[(date_to_year("2026-09-08"), "Navier–Stokes"), (date_to_year("2026-10-06"), "722篇手稿")]),
        None,
    ),
    (
        4.7, "2026-11-20", "黎曼猜想", "黎曼猜想 · 2026.11",
        "Alpöge公布与Claude合作完成的约1700万行Lean证明",
        dict(viz="riemann", first="167年后，Lean社区核验形式化证明",
             story="次日公布核验结果，数学家继续审读",
             major=280, cat="千禧难题",
             echo=[(date_to_year("2025-07-21"), "奥数金牌线"), (date_to_year("2026-09-08"), "Navier–Stokes"), (date_to_year("2026-10-06"), "722篇手稿")]),
        dict(dur=4.7, kind="claude_riemann",
             title="形式化证明通过核验，学界继续审读"),
    ),
    (
        4.7, "2026-12-19", "BSD秩猜想手稿", "BSD秩猜想 · 2026.12",
        "OpenAI发布有理数域上椭圆曲线的BSD秩猜想证明手稿",
        dict(viz="bsd", first="代数秩和解析秩是否总相同？",
             story="手稿仍待审读，一般情形下的首项系数公式尚未解决",
             major=280, cat="千禧难题",
             echo=[(date_to_year("2026-01-28"), "AlphaGenome"), (date_to_year("2026-09-08"), "Navier–Stokes"), (date_to_year("2026-11-20"), "黎曼猜想")]),
        dict(dur=4.7, kind="chatgpt_bsd",
             title="有理数域上的证明手稿 · 待审读"),
    ),
]

# A single schedule drives the clock, curve, illustration, flash feed and recap.
# Hold the event date through the reading interval. Only sweep the calendar
# across the edit, including the last short lead-in before ChatGPT.
KEYS = [(0.0, 1943.0), (INTRO_DUR, 1943.0)]
BEATS: list[dict] = []
CUTSCENES: list[dict] = []


def _schedule(start: float, beat: dict, cut: dict | None = None, *, post: bool = False) -> float:
    dur = _adaptive_duration(beat, post=post)
    close = round(start + dur * _S, 3)
    at = round(start + .55 * _S, 3)
    beat.update(open=start, at=at, close=close)
    BEATS.append(beat)
    year = beat["year"]
    KEYS.append((at, year))
    if cut:
        end = round(close + cut["dur"] * _S, 3)
        CUTSCENES.append(dict(t0=close, t1=end, date=year, **cut))
        KEYS.append((end, year))
        return end
    if beat["date"] == "2022-08-29":
        # Whisper and AlphaTensor must finish before the full-screen pause.
        KEYS.extend([(start + 1.05, year), (close - 2.55, date_to_year("2022-10-12"))])
    elif not beat.get("_trigger_wall"):
        KEYS.append((round(close - .65 * _S, 3), year))
    return close


_t = INTRO_DUR
for _beat in _PRE_BEATS:
    _t = _schedule(_t, _beat, post=False)

STOP = (_t, round(_t + 3.85 * _S, 3))
KEYS.append((STOP[1] - .3, date_to_year("2022-11-29")))
_t = STOP[1]
for _duration, _date, _lbl, _title, _desc, _kw, _cs in _POST_SPECS:
    _t = _schedule(_t, B(_duration, _date, _lbl, _title, _desc, **_kw), _cs, post=True)
    if _kw.get("_trigger_wall"):
        WALL = (_t, round(_t + 2.5 * _S, 3))
        EXCUSE = (WALL[1], round(WALL[1] + 2.6 * _S, 3))
        _t = EXCUSE[1]
        KEYS.append((_t, date_to_year(_date)))

OVERVIEW = (round(_t + .25 * _S, 3), round(_t + 2.2 * _S, 3))
KEYS.extend([(OVERVIEW[0], STORY_END), (OVERVIEW[1] + 35 * _S, STORY_END)])

# Ensure strict monotonicity on KEYS (time & year) for PchipInterpolator
for _k_i in range(1, len(KEYS)):
    if KEYS[_k_i][0] <= KEYS[_k_i - 1][0] or KEYS[_k_i][1] < KEYS[_k_i - 1][1]:
        raise ValueError(f"Out-of-order timeline anchors: {KEYS[_k_i-1:_k_i+1]}")

_story = PchipInterpolator([k[0] for k in KEYS], [k[1] for k in KEYS], extrapolate=True)


def story(t: float) -> float:
    return min(float(_story(t)), STORY_END)


def story_vec(ts: np.ndarray) -> np.ndarray:
    return np.minimum(_story(ts), STORY_END)


def has_img(name: str | None) -> bool:
    return bool(name) and all((IMG_DIR / n).exists() for n in name.split("|"))


# Round longer intervals. The last comparison uses elapsed calendar days.
CLOSING = [
    ("从ELIZA到ChatGPT", "约57年"),
    ("从深蓝击败卡斯帕罗夫到AlphaGo战胜李世石", "约19年"),
    ("从Transformer到ChatGPT", "约5年半"),
    ("从AlphaFold 2到AlphaGenome论文发表", "约5年"),
    ("从Sora预览到Veo 3同步生成音画", "15个月"),
    ("从奥数银牌水平到金牌水平", "约1年"),
    ("从流体方程到BSD秩猜想，两份手稿相隔", "102天"),
]
CLOSING_T0 = round(OVERVIEW[1] + 1.8 * PACING_UNIT, 3)
CLOSING_TS = [round(CLOSING_T0 + 1.95 * PACING_UNIT * k, 3) for k in range(len(CLOSING))]
QUESTION_T = round(CLOSING_TS[-1] + 2.0 * PACING_UNIT, 3)
FADE = (round(QUESTION_T + 3.4 * _S, 3), round(QUESTION_T + 4.6 * _S, 3))
DURATION = round(FADE[1], 2)

# Smaller breakthroughs popping into the side feed (multi-domain audited against data/milestones.csv)
FLASH = [
    ("1946-02-14", "ENIAC", "通用电子数字计算机亮相", None),
    ("1974-08", "Werbos", "论文提出反向传播雏形", "论文"),
    ("1979-07-15", "BKG 9.8", "7比1胜双陆棋世界冠军", "表演赛"),
    ("1980-04", "新认知机", "卷积神经网络前身", "论文"),
    ("1982-04-15", "Hopfield网络", "提出联想记忆模型", "论文"),
    ("1985-03", "玻尔兹曼机", "能量模型与随机网络基石", "论文"),
    ("1989-05", "Q学习", "强化学习经典算法", "论文"),
    ("1989-12", "LeNet读邮编", "卷积网络识别手写数字", "论文"),
    ("2011-02-16", "IBM沃森", "击败两位问答赛冠军", "竞赛"),
    ("2012-06-26", "谷歌大脑", "用1.6万个CPU核心学认猫脸", None),
    ("2013-12-19", "DQN", "看着屏幕，自学打游戏", None),
    ("2014-01-26", "谷歌收购DeepMind", "", "新闻"),
    ("2015-02-06", "ImageNet认图", "PReLU前五错误率4.94%", "论文"),
    ("2015-03-12", "扩散模型", "从噪声里还原图像", None),
    ("2015-11-09", "谷歌开源TensorFlow", "", None),
    ("2015-12-08", "百度Deep Speech 2", "一个架构识别中英文语音", None),
    ("2015-12-11", "OpenAI宣布成立", "", "新闻"),
    ("2016-05-18", "谷歌TPU", "AI专用芯片", None),
    ("2016-09-27", "谷歌翻译", "中译英改用神经网络", None),
    ("2016-10-18", "语音识别", "英语电话转写接近人工", "测试"),
    ("2017-05-27", "AlphaGo", "3比0战胜柯洁", "围棋"),
    ("2017-12-01", "百度规模定律研究", "数据越多，误差可预测地下降", None),
    ("2018-03-27", "World Models", "让AI在自己的梦境里学习", "论文"),
    ("2018-06-11", "GPT-1", "预训练加微调，1.17亿参数", None),
    ("2019-02-14", "GPT-2", "介绍15亿参数版，先发小模型", None),
    ("2019-03-27", "2018年图灵奖", "公布三位深度学习先驱获奖", "新闻"),
    ("2019-10-30", "AlphaStar", "星际争霸2三族宗师级", "电竞"),
    ("2019-11-19", "MuZero", "学习用于规划的环境模型", "论文"),
    ("2020-10-22", "ViT", "图片切块交给Transformer", "论文"),
    ("2021-01-05", "CLIP", "图文联合学习，零样本识图", "论文"),
    ("2021-06-29", "GitHub Copilot", "AI帮程序员写代码", None),
    ("2022-04-06", "DALL·E 2", "公布文生图研究预览", None),
    ("2022-07", "Midjourney", "绘图工具开放试用", None),
    ("2022-09-21", "Whisper", "开源多语种语音识别", None),
    ("2022-10-05", "AlphaTensor", "改进特定矩阵乘法算法", "论文"),
    ("2022-12-19", "DiT", "扩散模型换上Transformer架构", "论文"),
    ("2023-02-24", "LLaMA", "获批研究者可申请权重", None),
    ("2023-03-16", "百度文心一言", "对话模型开启邀请测试", None),
    ("2023-03-22", "公开信", "呼吁暂停训练更强模型半年", "新闻"),
    ("2023-03-27", "威尔·史密斯吃面", "早期模型生成，动作扭曲", None),
    ("2023-04-05", "Segment Anything", "按提示分割图像中的物体", "论文"),
    ("2023-05-01", "辛顿离开谷歌", "公开警告AI风险", "新闻"),
    ("2023-07-28", "RT-2", "看图听令的机器人模型", "论文"),
    ("2023-08-30", "Swift无人机", "竞速击败人类世界冠军", "竞赛"),
    ("2023-11-14", "GraphCast", "一分钟内预测十天天气", "论文"),
    ("2023-11-17", "OpenAI风波", "奥特曼离任，当月回归", "新闻"),
    ("2023-11-29", "GNoME", "预测220万种候选晶体", "论文"),
    ("2023-12-14", "FunSearch", "在数学难题上找到新构造", "论文"),
    ("2024-01-17", "AlphaGeometry", "历史几何题30道解出25道", "论文"),
    ("2024-02-15", "Gemini 1.5 Pro", "百万token上下文限量预览", None),
    ("2024-03-04", "Claude 3", "Opus与Sonnet率先开放", None),
    ("2024-05-08", "AlphaFold 3", "预测生物分子复合物结构", "论文"),
    ("2024-05-13", "宇树G1", "人形机器人9.9万元起", None),
    ("2024-06-06", "快手可灵", "文生视频模型开放邀测", None),
    ("2024-06-18", "英伟达", "市值登顶全球第一", "新闻"),
    ("2024-06-20", "Claude 3.5 Sonnet", "上线并预览Artifacts工作区", None),
    ("2024-06-25", "ESM3", "模型设计出新荧光蛋白", "研究"),
    ("2024-08-01", "欧盟AI法案", "法案生效，分阶段实施", "新闻"),
    ("2024-09-19", "Qwen2.5", "多款模型开放权重", None),
    ("2024-10-31", "π0", "一个模型控制多种机器人", "论文"),
    ("2024-12-04", "Genie 2", "一张图生成可玩的3D世界", "论文"),
    ("2024-12-11", "Gemini 2.0", "面向智能体时代的新底座", None),
    ("2024-12-16", "Veo 2", "最高4K视频生成", None),
    ("2024-12-20", "o3", "ARC-AGI高算力配置87.5%", None),
    ("2024-12-26", "DeepSeek-V3", "正式训练估算约558万美元", None),
    ("2025-01-06", "NVIDIA Cosmos", "面向机器人的世界基础模型", None),
    ("2025-01-21", "星际之门", "计划四年内投资5000亿美元", "新闻"),
    ("2025-02-19", "AI co-scientist", "多智能体协同提出生物医药假说", "论文"),
    ("2025-02-24", "Claude Code", "终端编程助手开启研究预览", None),
    ("2025-03-12", "AI Scientist-v2", "研讨会评分达线，复审前撤稿", "论文"),
    ("2025-03-25", "GPT-4o画图", "在对话中生成和修改图片", None),
    ("2025-04-02", "DreamerV3", "《自然》刊发自主采集钻石研究", "论文"),
    ("2025-04-29", "Qwen3", "开源模型支持深度思考模式", None),
    ("2025-04-30", "DeepSeek-Prover-V2", "MiniF2F测试通过率88.9%", "论文"),
    ("2025-05-14", "AlphaEvolve", "减少四阶复矩阵相乘的乘法次数", "论文"),
    ("2025-05-16", "Codex", "OpenAI云端软件工程代理", None),
    ("2025-05-22", "Claude Opus 4", "在乐天的代码重构测试中运行7小时", None),
    ("2025-06-11", "V-JEPA 2", "看视频学出物理世界模型", "论文"),
    ("2025-06-11", "字节Seedance 1.0", "公开多镜头视频生成技术报告", None),
    ("2025-06-25", "AlphaGenome预览", "百万碱基基因组预测模型", "论文"),
    ("2025-07-09", "英伟达", "盘中市值突破4万亿美元", "新闻"),
    ("2025-07-17", "ChatGPT agent", "整合浏览器与代码替人办事", None),
    ("2025-08-07", "GPT-5", "快答与深度推理自动路由", None),
    ("2025-08-26", "Nano Banana", "用文字指令编辑和合成图片", None),
    ("2025-09-17", "R1登上《自然》", "用强化学习训练推理模型", "论文"),
    ("2025-09-30", "Sora 2", "视频与声音同步生成", None),
    ("2025-10-06", "ChatGPT", "周活跃用户达到8亿", "新闻"),
    ("2025-10-29", "英伟达", "盘中市值突破5万亿美元", "新闻"),
    ("2025-11-18", "Gemini 3", "多模态与深度思考再升级", None),
    ("2025-11-24", "Claude Opus 4.5", "加强编程与电脑操作能力", None),
    ("2025-11-27", "DeepSeekMath-V2", "测试2024年普特南试卷得118分", "论文"),
    ("2025-12-01", "DeepSeek-V3.2", "在思考模式中调用工具", None),
    ("2025-12-19", "Seed-Prover 1.5", "9小时解出普特南12题中的11题", "论文"),
    ("2026-01-22", "文心5.0", "2.4万亿参数全模态大模型", None),
    ("2026-01-27", "Kimi K2.5", "最多100个子智能体并行协作", None),
    ("2026-02-05", "Claude Opus 4.6", "百万token上下文进入测试", None),
    ("2026-02-05", "GPT-5.3-Codex", "早期版本已协助调试自身代码", None),
    ("2026-02-11", "Aletheia", "团队报告自主解出4个Erdős问题", "论文"),
    ("2026-02-16", "Qwen3.5", "397B多模态模型开放权重", None),
    ("2026-02-26", "Nano Banana 2", "多图编辑与文字渲染升级", None),
    ("2026-03-25", "Lyria 3", "歌曲生成接口开启预览", None),
    ("2026-04-02", "Gemma 4", "谷歌新一代开放权重模型", None),
    ("2026-04-09", "豆包全双工语音", "边听边说抗干扰语音交互", None),
    ("2026-04-14", "Gemini Robotics", "发布ER 1.6，能读取仪表", None),
    ("2026-04-16", "Claude Opus 4.7", "复杂软件工程与视觉加强", None),
    ("2026-04-23", "GPT-5.5", "编码、操作电脑与知识工作升级", None),
    ("2026-04-24", "DeepSeek-V4", "国产第四代旗舰预览上线", None),
    ("2026-05-19", "Gemini 3.5 Flash", "编码与长程代理主力升级", None),
    ("2026-05-25", "宇树WVLA2.0", "演示在干扰下整理会议室", None),
    ("2026-06-09", "Claude Fable 5", "与Mythos 5采用不同访问限制", None),
    ("2026-06-09", "Embodied-R1.5", "公布8B具身推理模型研究", "论文"),
    ("2026-06-24", "红皇后哥德尔机", "智能体和评估器共同迭代", "论文"),
    ("2026-06-30", "Gemini Omni Flash", "对话式视频生成与编辑开启预览", None),
    ("2026-07-08", "GPT-Live-1", "ChatGPT推出全双工语音", None),
    ("2026-07-09", "GPT-5.6", "编码、科学计算与网络安全升级", None),
    ("2026-07-24", "Claude Opus 5", "编码与长程任务模型更新", None),
    ("2026-07-30", "Gemini Robotics ER 2", "预览流式具身推理", None),
    ("2026-07-31", "Seedance 2.5", "30秒多模态参考与视频叙事", None),
    ("2026-08-05", "SeedRealtime", "全双工实时看听说交互", None),
    ("2026-09-03", "GPT-6 Astra", "OpenAI发布新一代推理模型", None),
    ("2026-09-10", "DeepSeek-V4.1-Flash", "新增原生视觉能力", None),
    ("2026-09-15", "Gemini 3.8 Live", "实时语音对话支持后台推理", None),
    ("2026-09-22", "Claude Opus 5.5", "面向长程编程任务", None),
    ("2026-09-29", "GPT-6.1 Sol", "更新编码与电脑操作能力", None),
    ("2026-10-01", "BootLoops", "物理学家借助Claude开发计算工具", None),
    ("2026-10-26", "指数时间假设", "OpenAI发布反证手稿，待独立核验", "论文"),
    ("2026-11-23", "Valiant猜想", "OpenAI公开代数复杂性证明手稿", "论文"),
    ("2026-12-12", "十二月数学手稿", "新发12篇，涉及abc猜想等", "论文"),
    ("2026-12-14", "Beal猜想", "OpenAI另发四篇相关手稿", "论文"),
    ("2026-12-17", "《科学》年度突破", "AI对数学研究的影响位列首位", "新闻"),
]

FL_LIFE = round(3.05 * _S, 3)
FL_LIFE_FAST = round(3.15 * _S, 3)
CD_FROM = date_to_year("2017-06-12")

TFs = (date_to_year("2017-06-12"), "Transformer")
FLASH_SRC = {
    "Hopfield网络": [(date_to_year("1943-12"), "神经元模型")], "LeNet读邮编": [(date_to_year("1980-04"), "新认知机"), (date_to_year("1986-10-09"), "反向传播")],
    "DQN": [(date_to_year("1989-05"), "Q学习"), (date_to_year("2012-10-13"), "AlexNet")], "玻尔兹曼机": [(date_to_year("1982-04-15"), "Hopfield网络")],
    "GPT-1": [TFs], "GPT-2": [TFs, (date_to_year("2018-06-11"), "GPT-1")], "LLaMA": [TFs], "Gemini": [TFs], "Claude 3": [TFs],
    "DALL·E 2": [(date_to_year("2015-03-12"), "扩散模型"), (date_to_year("2021-01-05"), "DALL·E")], "Midjourney": [(date_to_year("2015-03-12"), "扩散模型")],
    "快手可灵": [(date_to_year("2022-12-19"), "DiT")], "字节Seedance 1.0": [(date_to_year("2022-12-19"), "DiT")],
    "Sora 2": [(date_to_year("2024-02-15"), "Sora")], "Seedance 2.5": [(date_to_year("2026-02-12"), "Seedance 2.0")], "Veo 2": [(date_to_year("2015-03-12"), "扩散模型")],
    "ViT": [TFs], "CLIP": [TFs], "DiT": [TFs, (date_to_year("2015-03-12"), "扩散模型")],
    "Genie 2": [(date_to_year("2024-02-26"), "Genie")], "π0": [(date_to_year("2023-07-28"), "RT-2")], "NVIDIA Cosmos": [(date_to_year("2018-03-27"), "World Models")],
    "DreamerV3": [(date_to_year("2018-03-27"), "World Models")], "V-JEPA 2": [(date_to_year("2018-03-27"), "World Models")],
    "MuZero": [(date_to_year("2017-10-18"), "AlphaGo Zero")], "GPT-4o画图": [(date_to_year("2024-05-13"), "GPT-4o")],
    "AlphaFold 3": [(date_to_year("2020-11-30"), "AlphaFold 2")], "ESM3": [TFs], "DeepSeek-V3": [TFs], "o3": [(date_to_year("2024-09-12"), "o1")],
    "Codex": [(date_to_year("2021-06-29"), "GitHub Copilot")], "Claude Code": [(date_to_year("2021-06-29"), "GitHub Copilot")],
    "AlphaEvolve": [(date_to_year("2023-12-14"), "FunSearch")], "R1登上《自然》": [(date_to_year("2025-01-20"), "DeepSeek-R1")],
    "DeepSeekMath-V2": [(date_to_year("2025-01-20"), "DeepSeek-R1")], "GPT-5": [(date_to_year("2024-05-13"), "GPT-4o"), (date_to_year("2024-09-12"), "o1")],
    "AlphaGeometry": [TFs], "RT-2": [TFs], "威尔·史密斯吃面": [(date_to_year("2015-03-12"), "扩散模型")],
    "Claude 3.5 Sonnet": [(date_to_year("2024-03-04"), "Claude 3")],
    "十二月数学手稿": [(date_to_year("2026-10-06"), "722篇手稿")],
}

KEEP = [
    (date_to_year("1950-10"), "图灵测试"), (date_to_year("1956-06-18"), "达特茅斯会议"), (date_to_year("1958-07"), "感知机"), (date_to_year("1974"), "第一次寒冬"),
    (date_to_year("1986-10-09"), "反向传播"), (date_to_year("1987"), "第二次寒冬"), (date_to_year("1997-05-11"), "深蓝"), (date_to_year("2012-10-13"), "AlexNet"),
    (date_to_year("2016-03-15"), "AlphaGo"), (date_to_year("2017-06-12"), "Transformer"), (date_to_year("2020-05-28"), "GPT-3"), (date_to_year("2020-11-30"), "AlphaFold 2"),
    (date_to_year("2022-11-30"), "ChatGPT"), (date_to_year("2023-03-14"), "GPT-4"), (date_to_year("2024-05-13"), "GPT-4o"), (date_to_year("2024-09-12"), "o1"),
    (date_to_year("2025-01-20"), "DeepSeek-R1"), (date_to_year("2025-07-21"), "奥数金牌线"), (date_to_year("2025-11-19"), "编程智能体"),
    (date_to_year("2026-01-28"), "AlphaGenome"), (date_to_year("2026-02-16"), "人形机器人"), (date_to_year("2026-07-16"), "万亿参数"),
    (date_to_year("2026-09-08"), "Navier–Stokes"), (date_to_year("2026-11-20"), "黎曼猜想"), (date_to_year("2026-12-19"), "BSD猜想"),
]

LANDMARKS = [
    (date_to_year("1943-12"), "1943", "神经元模型"), (date_to_year("1950-10"), "1950", "图灵测试"), (date_to_year("1956-06-18"), "1956", "达特茅斯会议"),
    (date_to_year("1958-07"), "1958", "感知机"), (date_to_year("1974"), "1974", "第一次寒冬"), (date_to_year("1986-10-09"), "1986", "反向传播"),
    (date_to_year("1987"), "1987", "第二次寒冬"), (date_to_year("1997-05-11"), "1997", "深蓝"), (date_to_year("2012-10-13"), "2012", "AlexNet"),
    (date_to_year("2016-03-15"), "2016", "AlphaGo"), (date_to_year("2017-06-12"), "2017", "Transformer"), (date_to_year("2020-11-30"), "2020", "AlphaFold 2"),
    (date_to_year("2022-11-30"), "2022.11", "ChatGPT"), (date_to_year("2023-03-14"), "2023.03", "GPT-4"), (date_to_year("2024-09-12"), "2024.09", "o1"),
    (date_to_year("2025-01-20"), "2025.01", "DeepSeek-R1"), (date_to_year("2025-07-21"), "2025.07", "奥数金牌线"),
    (date_to_year("2026-01-28"), "2026.01", "AlphaGenome"), (date_to_year("2026-02-16"), "2026.02", "人形机器人"),
    (date_to_year("2026-09-08"), "2026.09", "Navier–Stokes"), (date_to_year("2026-11-20"), "2026.11", "黎曼猜想"),
    (date_to_year("2026-12-19"), "2026.12", "BSD秩猜想"),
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
    holds = sorted([STOP, WALL, EXCUSE, *[(cs["t0"], cs["t1"]) for cs in CUTSCENES]])
    out = []
    # Stagger dense bursts, never earlier than the actual curve crossing and never hidden by holds.
    last = -1.0
    for d, name, txt, tag in FLASH:
        y = date_to_year(d)
        i = int(np.searchsorted(ys, y))
        if i >= len(ts):
            continue
        yyyy = int(d[:4])
        last = max(last + 0.22, float(ts[i]))
        if len(out) >= FLASH_MAX:
            prior = out[-FLASH_MAX]
            last = max(last, prior["t"] + fl_life(prior["year"]) + 0.02)
        # Keep every flash's full 2.0s readability window clear of full-screen interludes/holds.
        changed = True
        while changed:
            changed = False
            for ha, hb in holds:
                if last < hb and last + 2.05 > ha:
                    last = hb + 0.04
                    changed = True
            if len(out) >= FLASH_MAX:
                prior = out[-FLASH_MAX]
                min_t = prior["t"] + fl_life(prior["year"]) + 0.02
                if last < min_t:
                    last = min_t
                    changed = True
        out.append(
            dict(
                t=round(last, 3),
                year=y,
                name=name,
                text=txt,
                tag=tag,
                dl=d[5:].replace("-", ".") if yyyy >= 2026 else d[:7].replace("-", "."),
            )
        )
    return out


def flash_layout(t: float, hxp: float, hyp: float, y0: float | None = None):
    from .config import smooth

    act = sorted([f for f in flashes() if 0 <= t - f["t"] < fl_life(f["year"])], key=lambda f: -f["t"])
    act = act[:FLASH_MAX]
    out = []
    y = y0 if y0 is not None else hyp + 128
    for f in act:
        age = t - f["t"]
        life = fl_life(f["year"])
        a = float(smooth(age / 0.15)) * (1 - float(smooth((age - life + 0.5) / 0.5)))
        h = 66 if (f["text"] or f["tag"]) else 46
        k = float(smooth(age / 0.25))
        out.append((f, y - (1 - k) * 0.45 * h, a * k * k, h))
        y += h * k
    return out
