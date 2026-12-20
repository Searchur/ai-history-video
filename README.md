# ai-history-video — AI 发展史（代码化 4K 视频渲染工程）

> **从 1943 年人工神经元至今：用 Python + Cairo 程序化渲染一条会发光的 AI 演进曲线。全量视觉素材已本地内置，无固定背景音乐绑定，可自由搭配任意配乐，并支持随时间轴持续扩展更新。**

---

## 核心特性

- **全量视觉素材本地预置，构建零下载**
  - `assets/images/` 与 `assets/images/press/` 内置全部 **43 张** 精选素材（5 张分时代硬件底板 + 25 张经典论文首页与实验图表 + 13 张历史档案与专题配图），详见 [`assets/images/LICENSES.md`](assets/images/LICENSES.md)。
  - `assets/claude_chan/` 内置三套暗金学院风角色立绘（`ponder` / `breakthrough` / `riemann`），并支持通过 `--no-claude` 一键切换为纯历史档案图模式。
  - 内置 `imageio-ffmpeg` 自动回退：即使系统 PATH 未配置 `ffmpeg`，也可在 Windows / macOS / Linux 开箱即跑。
- **自由搭配任意背景音乐**
  - 默认输出纯净无声 MP4 视频，方便直接导入剪映、Premiere、DaVinci Resolve 等工具自由剪辑配乐。
  - 也可通过 `--audio path/to/your_music.mp3` 一键混入任意本地音频（支持 `mp3 / wav / m4a / flac / ogg`），自动适配时长循环、结尾淡出并做 `-14 LUFS` 响度标准化。
- **原生 4K 矢量渲染 & 跨平台**
  - 逻辑坐标与物理像素解耦（默认 `4k` = `3840×2160 @ 30fps`，支持 `--res 1080p` / `720p` 快速预览与 `--orient portrait` 竖屏输出）。
  - 发光曲线、算法可视化动画、中文宋体与数学公式均按目标分辨率原生矢量光栅化。
- **数据驱动，便于持续更新**
  - 时间轴终点、曲线刻度、距 GPT-3.5 天数与封面时间范围均直接从 `data/milestones.csv` 动态计算，后续只需向 `data/` 与 `timeline.py` 追加新节点即可持续更新。

---

## 目录结构

```text
ai-history-video/
├── pyproject.toml                  # uv / Hatchling 项目配置（Python 3.11–3.13）
├── LICENSE                         # MIT License
├── docs/
│   └── copy.md                     # 发布标题、简介与章节文案参考
├── data/
│   ├── milestones.csv              # 核实时间轴里程碑数据（可持续追加更新）
│   ├── builds_on.csv               # 技术前置依赖图谱
│   ├── quotes.csv                  # 核实原话与背景故事
│   └── openai_math_families.json   # 片尾手稿墙标题库
├── assets/
│   ├── claude_chan/                # 三套角色立绘（ponder / breakthrough / riemann）
│   ├── cover/                      # 自动生成的原生 4K 封面
│   └── images/                     # 全部 43 张本地预置历史照片、论文首页、实验图表与 press/ 配图
│       └── LICENSES.md             # 完整视觉素材来源、许可与署名清单
└── src/ai_history/
    ├── assets.py                   # 离线素材清单校验与 FFmpeg 自动解析
    ├── config.py                   # 路径、分辨率规格、跨平台字体与配色
    ├── data_loader.py              # 动态时间边界、里程碑曲线 I(t) 与数据加载
    ├── timeline.py                 # 全片时间轴、主节点、侧边快讯与节奏编排
    ├── formulas.py                 # 背景飘浮经典数学公式
    ├── viz.py                      # 各类算法与数学突破动态可视化
    ├── graphics.py                 # 4K 表面工具、时代底板与立绘羽化合成
    ├── renderer.py                 # 主帧渲染器与 4K 封面生成器
    ├── coldopen.py                 # 4K 封面片头动画生成器
    └── cli.py                      # 统一命令行入口 `ai-history`
```

---

## 快速开始

安装 [uv](https://docs.astral.sh/uv/) 即可一键配置环境（Python 3.12 与 FFmpeg 均会自动就绪，**所有视觉素材均已在仓库中，无需额外下载**）：

```powershell
# 1. 安装依赖（一次性）
uv sync --python 3.12

# 2. 校验本地全部数据与视觉素材完整性
uv run ai-history check --strict

# 3. 生成原生 4K 封面
uv run ai-history --res 4k cover

# 4. 抽取指定秒数关键帧与拼图预览（快速预览可加 --res 1080p）
uv run ai-history --res 1080p snap 9.2 125.1 144.5 175.4 198.6 221.8 241.1 299.0 320.0

# 5. 渲染完整 4K 无声成片（方便自行配乐）
uv run ai-history --res 4k assemble --jobs 12

# 6. 或直接混入你自己的任意背景音乐
uv run ai-history --res 4k assemble --jobs 12 --audio path/to/music.mp3
```

### 常用参数

| 参数 / 子命令 | 说明 |
|---|---|
| `--res 4k \| 1080p \| 720p` | 输出分辨率（默认 `4k`） |
| `--orient landscape \| portrait` | 横屏 16:9 或竖屏 9:16（默认 `landscape`） |
| `--no-claude` | 关闭右侧角色立绘，改显示对应节点历史/论文图 |
| `--audio <PATH>` | 为 `render` / `assemble` 混入任意本地音乐文件（自动循环/裁切、淡出与 `-14 LUFS` 标准化） |
| `--no-coldopen` | 跳过 3 秒封面片头，直接从正片开头渲染 |
| `--codec x264 \| nvenc` | 选择 CPU 软编（`x264`）或 NVIDIA 硬件编码（`nvenc`） |
| `render [a] [b]` | 仅渲染指定时间段 `[a, b]`（秒） |

---

## 持续更新里程碑

1. 在 `data/milestones.csv` 中按 `YYYY-MM-DD` 格式追加新事件（时间轴终点与天数统计会自动跟随更新）。
2. 在 `src/ai_history/timeline.py` 的 `KEYS` / `BEATS` / `FLASH` / `LANDMARKS` 中按需补充主镜头或侧边快讯。
3. 将新配图放入 `assets/images/` 并在 `assets/images/LICENSES.md` 记录来源，运行 `uv run ai-history check --strict` 验证即可。

---

## 许可与致谢

- **代码许可**：MIT License，详见 [`LICENSE`](LICENSE)。
- **素材授权**：历史档案、论文首页与新闻专题图各自受原始版权约束，详见 [`assets/images/LICENSES.md`](assets/images/LICENSES.md)。
- **致谢**：本项目灵感与早期原型参考自 [Nyarlathoteppppp/video-claude](https://github.com/Nyarlathoteppppp/video-claude)（MIT）及 [Re-Summer75/ai-history-film](https://github.com/Re-Summer75/ai-history-film)（MIT）。
