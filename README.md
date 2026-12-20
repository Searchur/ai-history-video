# ai-history-video — AI 发展史（代码化 4K 60fps HDR10 视频渲染工程）

> **从 1943 年人工神经元至今：用 Python + Cairo 程序化渲染一条会发光的 AI 演进曲线。全量视觉素材与中英数开源字体均已本地内置（零下载），正式版默认输出符合 B 站「4K · 60 帧 · HDR 真彩」投稿规范的 10-bit HEVC HDR10 成片，测试版支持一键输出 720p 30fps 快速预览，输出文件名自动附加日期且不随仓库同步。**

---

## 核心特性

- **全量视觉与字体资产本地预置，构建零下载**
  - `assets/fonts/` 内置全部 **4 个** SIL OFL 1.1 开源字体（`NotoSerifSC-VF.ttf` 思源宋体可变字重、`STIXTwoText-Regular.ttf` / `Bold.ttf`、`STIXTwoMath-Regular.ttf`），由 `fonts.py` 在进程内直接加载到 Cairo（Windows DirectWrite / macOS CoreText / Linux Fontconfig），无需系统安装也无需联网下载，并自带跨字体缺字自动回退（如 `Erdős`、`≠`）。详见 [`assets/fonts/LICENSES.md`](assets/fonts/LICENSES.md)。
  - `assets/images/` 与 `assets/images/press/` 内置全部 **43 张** 精选视觉素材（5 张分时代硬件底板 + 25 张经典论文首页与实验图表 + 13 张历史档案与专题配图），详见 [`assets/images/LICENSES.md`](assets/images/LICENSES.md)。
  - `assets/characters/`内置8张透明立绘。使用`--no-claude`可隐藏全部角色并保留居中演示。
  - 内置 `imageio-ffmpeg` 自动回退：即使系统 PATH 未配置 `ffmpeg`，也可开箱即跑。
- **双档输出预设：B 站正式版（4K 60fps HDR10） & 快速测试版（720p 30fps SDR）**
  - **正式版（`--profile release`，默认）**：原生 4K `3840×2160`、`60 fps` 恒定帧率（CFR）、**HEVC (H.265) Main 10 (`hvc1`)**、`yuv420p10le` 10-bit、**Rec.2100 PQ (`bt2020` / `smpte2084` / `bt2020nc`)**，通过 `zscale` 做色彩管理转换并写入标准 Mastering Display 与 MaxCLL/MaxFALL SEI 元数据，VBV 峰值限幅 45 Mbps（低于 B 站 60 Mbps 上限），GOP 固定 2 秒（120 帧）。
  - **测试版（`--profile test`）**：`1280×720`、`30 fps` CFR、Rec.709 8-bit `H.264`（`libx264`），几分钟即可出全片用于审片校对。
  - **直接进入正片**：默认不拼接 3 秒静态封面片头，直接从 1943 年平滑开场（如需封面片头可通过 `--coldopen` 开启）。
- **时间戳防覆盖命名 & 封面统一输出至 `output/`**
  - 所有渲染视频自动在文件名末尾追加 `YYYYMMDD_HHMMSS`（精确到分秒，如 `output/ai_history_test_720p30_20261220_200512.mp4`），并内置同名序号防覆盖保护，新生成视频永不覆盖旧文件。
  - 所有封面页（`cover` 与 `assemble`）统一输出到 `output/` 目录（如 `output/cover_landscape_4k_20261220_200512.jpg`）。
  - `output/` 及常见视频后缀（`*.mp4 / *.mkv / *.mov / *.webm` 等）均已写入 `.gitignore`，输出不进入 Git 同步。
- **时间轴和七段角色动画**
  - 正片约5分40秒，覆盖1943年至2026年12月19日。271条里程碑用于绘制曲线，66个主场景和130条快讯由时间表编排。曲线高度取决于叙事权重，仅示意发展节奏。年月精度的事件按月中定位，只知年份时按年中定位。
  - 日期、图注和出处见[早期主线及配图](docs/history-early.md)、[早期快讯与前驱关系](docs/audit-through-2022.md)、[2023-2025年核查](docs/audit-2023-2025.md)和[2026年校勘](docs/audit-2026.md)。
  - 中上区随事件播放原理图、对照图或档案。七段过场分别示范对话写作、24点、几何作图、调控信号、流体涡旋、临界线和椭圆曲线。演示由程序绘制，角色为同人形象。10月手稿墙按10月7日修订目录展示372组标题。
  - `assets/characters/` 已内置 8 张高分辨率透明通道动漫立绘，提取自开源项目 [`lmy414/ai-chan-sheets`](https://github.com/lmy414/ai-chan-sheets) 的 **CC BY-NC-SA 4.0** 设定图，角色原设署名 **ZipZipPipe（胖次狐）**，详见 [`assets/characters/README.md`](assets/characters/README.md)。
- **自由搭配任意背景音乐**
  - `music/`和`assets/music/`均留在本机，Git忽略任意层级的同名音乐目录。
  - 默认输出纯净无声 MP4，方便直接导入剪映、Premiere、DaVinci Resolve 自由配乐。
  - 也可通过 `--audio path/to/music.mp3` 一键混入本地音频，自动循环/裁切、结尾 3 秒淡出、`-14 LUFS` 响度标准化，并以符合 B 站规范的 **AAC 立体声 48 kHz（正式版 320 kbps / 测试版 192 kbps）** 封装。

---

## B 站「4K · 60 帧 · HDR 真彩」投稿规格对照

| 规格项 | B 站平台要求 / 推荐 | 本项目 `release` 档实现 |
|---|---|---|
| 分辨率 | `3840×2160`（16:9，短边 > 1600px，逐行扫描） | `3840×2160` 逐行，SAR `1:1` |
| 帧率 | 整数恒定帧率（最高 120fps，推荐 `60fps` CFR） | `60 fps` 严格 CFR（`-fps_mode cfr -r 60`） |
| 视频编码 | HDR 真彩推荐 **HEVC (H.265) Main 10** | `libx265` / `hevc_nvenc`，`-profile:v main10`，`-tag:v hvc1` |
| 色深与采样 | `10-bit`、`YUV 4:2:0`（Limited / TV Range） | `yuv420p10le` / `p010le`，`color_range=tv` |
| 色彩空间与传递函数 | **Rec.2100 PQ**（`BT.2020` + `SMPTE ST 2084`） | `zscale` 精确色彩转换 + `bt2020` / `smpte2084` / `bt2020nc` |
| HDR10 静态元数据 | Mastering Display + MaxCLL/MaxFALL SEI | Display P3 1000-nit 母版元数据 + `max-cll=400,120`，`hdr10=1` |
| 码率与 GOP | 峰值 ≤ 60 Mbps，建议均值 16–25 Mbps；GOP ≤ 10s | CRF 18 + VBV 限幅 45 Mbps / 60 Mbps；GOP 固定 2 秒（120 帧） |
| 封装格式 | `.mp4` / `.mov`（单视频轨 + 可选单音频轨） | `.mp4` + `-movflags +faststart`（网页端流式秒开） |
| 音频规格（加 `--audio` 时） | AAC，≤ 320 kbps，44.1 / 48 kHz，≤ 2 声道 | AAC `320 kbps`、`48 kHz`、双声道立体声、`-14 LUFS` |

> **投稿提示**：上传后 B 站会先完成基础清晰度转码，4K / 60 帧 / HDR 真彩档位需等待后台高清转码完成后陆续展示；观众端需在支持 HDR 显示的设备及浏览器/客户端中以大会员身份切换「HDR 真彩」。

---

## 目录结构

```text
ai-history-video/
├── pyproject.toml                  # uv / Hatchling 项目配置（Python 3.11–3.13）
├── .gitignore                      # 排除 output/ 与所有视频输出文件，不随仓库同步
├── LICENSE                         # MIT License
├── docs/
│   └── copy.md                     # 发布标题、简介与章节文案参考
├── data/
│   ├── milestones.csv              # 核实时间轴里程碑数据（可持续追加更新）
│   ├── builds_on.csv               # 技术前置依赖图谱
│   ├── quotes.csv                  # 核实原话与背景故事
│   └── openai_math_families.json   # 10月7日手稿墙标题库
├── assets/
│   ├── fonts/                      # 本地预置 4 个开源字体（Noto Serif SC + STIX Two Text/Math）
│   │   └── LICENSES.md             # 字体来源与 SIL OFL 1.1 授权说明
│   ├── claude_chan/                # 三套角色立绘（ponder / breakthrough / riemann）
│   ├── cover/                      # 原生 4K 封面
│   └── images/                     # 全部 43 张本地预置历史照片、论文首页、实验图表与 press/ 配图
│       └── LICENSES.md             # 完整视觉素材来源、许可与署名清单
└── src/ai_history/
    ├── assets.py                   # 离线数据/字体/素材完整性校验与 FFmpeg 自动解析
    ├── fonts.py                    # 跨平台进程内字体加载器（免安装/零下载 + 缺字自动回退）
    ├── encoding.py                 # B 站 4K60 HDR10 & SDR FFmpeg 色彩管理、编码与无损拼接
    ├── config.py                   # 路径、release/test 预设、HDR10 参数与配色
    ├── data_loader.py              # 动态时间边界、里程碑曲线 I(t) 与数据加载
    ├── timeline.py                 # 全片时间轴、主节点、侧边快讯与节奏编排
    ├── stage.py                    # 主场景排版、图注和分步演示
    ├── cutscenes.py                # 七段角色动画和对应的动态示意图
    ├── viz.py                      # 各类算法与数学突破动态可视化
    ├── graphics.py                 # 4K 表面工具、时代底板与立绘羽化合成
    ├── renderer.py                 # 主帧渲染器与 4K 封面生成器
    ├── coldopen.py                 # 支持任意分辨率/帧率/HDR10 的封面片头动画生成器
    └── cli.py                      # 统一命令行入口 `ai-history`
```

---

## 快速开始

安装 [uv](https://docs.astral.sh/uv/) 即可一键配置环境（**所有字体与视觉素材均已在仓库中，无需额外下载**）：

```powershell
# 1. 安装依赖（一次性）
uv sync --python 3.12

# 2. 校验本地全部数据、内置字体与视觉素材完整性
uv run ai-history check --strict
uv run python -m unittest discover -s tests

# 3. 渲染测试版全片（720p 30fps SDR，输出 output/ai_history_test_720p30_YYYYMMDD.mp4）
uv run ai-history --profile test assemble --jobs 12

# 4. 渲染正式版全片（B 站 4K 60fps HDR10，输出 output/ai_history_4k60_hdr_YYYYMMDD.mp4）
uv run ai-history --profile release assemble --jobs 12

# 5. 正式版直接混入你自己的任意背景音乐（AAC 320k / 48kHz / 立体声 / -14 LUFS）
uv run ai-history --profile release assemble --jobs 12 --audio path/to/music.mp3

# 6. 生成原生 4K 封面或抽取指定秒数预览图
uv run ai-history cover
uv run ai-history --profile test snap 1.8 119 164.7 211.8 231.4 250.9 290.1 312.9 320.7 337
```

### 常用参数

| 参数 / 子命令 | 说明 |
|---|---|
| `--profile release \| test` | 输出预设：`release`（默认，4K 60fps HDR10）或 `test`（720p 30fps SDR） |
| `--res 4k \| 1080p \| 720p` | 覆盖预设分辨率 |
| `--fps <INT>` | 覆盖预设帧率（如 `60`、`30`） |
| `--hdr` / `--sdr` | 强制启用 HDR10（10-bit PQ）或 SDR（8-bit Rec.709） |
| `--orient landscape \| portrait` | 横屏 16:9 或竖屏 9:16（默认 `landscape`） |
| `--no-claude` | 隐藏过场角色，居中显示动态图解 |
| `--name <STEM>` | 自定义输出文件名前缀（自动追加 `_YYYYMMDD`） |
| `--date YYYYMMDD` / `--no-date` | 自定义日期后缀或关闭自动日期后缀 |
| `--audio <PATH>` | 为 `render` / `assemble` 混入任意本地音乐文件 |
| `--coldopen` | 可选追加 3 秒封面片头动画（默认关闭，直接从 1943 年正片开场） |
| `--codec auto \| x265 \| x264 \| nvenc` | 编码器选择（默认 `auto`：HDR10 用 `x265`，SDR 用 `x264`；`nvenc` 自动选 `hevc_nvenc`/`h264_nvenc`） |
| `--keep-temp` | 保留 `output/chunks/` 临时分片（默认组装完成后自动清理） |
| `render [a] [b]` | 仅渲染指定时间段 `[a, b]`（秒） |

---

## 持续更新里程碑

1. 在 `data/milestones.csv` 中按 `YYYY-MM-DD` 格式追加新事件（时间轴终点与天数统计会自动跟随更新）。
2. 在 `src/ai_history/timeline.py` 的 `KEYS` / `BEATS` / `FLASH` / `LANDMARKS` 中按需补充主镜头或侧边快讯。
3. 将新配图放入 `assets/images/` 并在 `assets/images/LICENSES.md` 记录来源，运行 `uv run ai-history check --strict
uv run python -m unittest discover -s tests` 验证即可。

---

## 许可与致谢

- **代码许可**：MIT License，详见 [`LICENSE`](LICENSE)。
- **字体授权**：全部 4 个内置开源字体遵循 SIL OFL 1.1，详见 [`assets/fonts/LICENSES.md`](assets/fonts/LICENSES.md)。
- **视觉素材授权**：历史档案、论文首页与新闻专题图各自受原始版权约束，详见 [`assets/images/LICENSES.md`](assets/images/LICENSES.md)。
- **致谢**：本项目灵感与早期原型参考自 [Nyarlathoteppppp/video-claude](https://github.com/Nyarlathoteppppp/video-claude)（MIT）及 [Re-Summer75/ai-history-film](https://github.com/Re-Summer75/ai-history-film)（MIT）。
