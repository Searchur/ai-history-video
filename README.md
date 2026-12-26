# ai-history-video

用 Python + Cairo 程序化渲染 AI 发展史（1943 至今）演进曲线视频。视觉素材与开源字体均已本地内置，支持 4K 60fps HDR10 正式版与 720p 30fps 测试版一键输出。

## 主要特性

- **离线开箱即用**：开源字体（`assets/fonts/`）、历史档案与论文图表（`assets/images/`）及角色立绘（`assets/characters/`）均已本地内置，自带 `imageio-ffmpeg` 回退，无需额外下载。
- **双档输出预设**：
  - `release`（默认）：4K `3840×2160`、60fps CFR、10-bit HEVC HDR10（适配 B 站 4K 60 帧 HDR 真彩）。
  - `test`：`1280×720`、30fps SDR H.264，用于快速预览审片。
  - 所有视频与封面统一输出到 `output/`，自动追加时间戳防覆盖，不随 Git 同步。
- **时间轴与程序化演示**：基于里程碑数据动态生成演进曲线、主场景卡片、侧边快讯与过场动画；使用 `--no-characters` 可隐藏角色、仅保留居中动态图解。
- **自由配乐与微音效**：默认输出纯净无声 MP4；通过 `--audio` 一键混入单曲、多首曲目或整个音乐目录（2-pass 线性 `-14 LUFS` 响度标准化、多曲交叉淡化、首尾淡入淡出）；也可附加 `--sfx` 混入纯离线合成的纪录片微音效。`music/` 目录已由 `.gitignore` 忽略。
- **自动章节与字幕**：`assemble` 会把同步计算的章节表直接写入 MP4 原生章节轨道，并在 `output/` 输出可直接粘贴至 B 站简介的 `chapters_*.txt`；传入 `--srt` 可额外导出同步中文字幕。

## 快速开始

需安装 [uv](https://docs.astral.sh/uv/)（Python 3.11–3.13）：

```powershell
# 1. 安装依赖
uv sync

# 2. 校验离线资产并运行单元测试
uv run ai-history check --strict
uv run python -m unittest discover -s tests

# 3. 渲染测试版（720p 30fps SDR -> output/ai_history_test_720p30_YYYYMMDD_HHMMSS.mp4）
uv run ai-history --profile test assemble

# 4. 渲染正式版（4K 60fps HDR10 -> output/ai_history_4k60_hdr_YYYYMMDD_HHMMSS.mp4）
uv run ai-history --profile release assemble

# 5. 混入背景音乐
uv run ai-history --profile release assemble --audio music/bgm.mp3

# 6. 单独生成封面或抽帧预览
uv run ai-history cover
uv run ai-history --profile test snap 10 120 240
```

### 常用参数

| 参数 / 子命令 | 说明 |
|---|---|
| `--profile release \| test` | 切换 4K 60fps HDR10 正式版 / 720p 30fps 测试版 |
| `--orient landscape \| portrait` | 横屏 16:9（默认）或竖屏 9:16 |
| `--no-characters` | 隐藏过场角色立绘，居中展示动态图解 |
| `--pace <FLOAT>` | 调整整体播放节奏倍率（默认 `1.05` 纪录片节奏，如 `1.2` 紧凑版） |
| `--audio <PATH...>` | 为 `render` / `assemble` 混入本地音乐文件或目录（多曲自动交叉淡化） |
| `--sfx` | 合成并混入纯离线程序化纪录片微音效（可独立使用或与 `--audio` 叠混） |
| `--srt` | 导出与时间轴同步的中文 `.srt` 字幕文件 |
| `--coldopen` | 开头追加 3 秒封面片头（默认直接从 1943 年进入正片） |
| `--codec auto \| x265 \| x264 \| nvenc` | 指定编码器（默认按 HDR/SDR 自动选择） |
| `render [start] [end]` | 仅渲染指定时间段（秒） |

更多参数（如 `--res`、`--fps`、`--hdr/--sdr`、`--jobs`、`--name`）请运行 `uv run ai-history --help` 查看。

## 目录结构

```text
ai-history-video/
├── data/               # 里程碑、依赖关系、原话与手稿目录数据
├── assets/
│   ├── fonts/          # 内置开源字体（SIL OFL 1.1）
│   ├── characters/     # 按角色分目录存放的透明立绘
│   └── images/         # 历史档案、论文图表与专题配图
├── docs/               # 史料校勘记录与发布文案参考
├── src/ai_history/     # 渲染器、时间轴、过场动画、编码与 CLI 源码
└── tests/              # 单元测试
```

## 史料核查与更新

- 史料来源与配图核对见 [早期主线及配图](docs/history-early.md)、[早期快讯与前驱](docs/audit-through-2022.md)、[2023–2025 核查](docs/audit-2023-2025.md)、[2026 校勘](docs/audit-2026.md)；发布标题与章节文案参考见 [docs/copy.md](docs/copy.md)。
- 追加新事件时，按顺序更新 `data/milestones.csv`、`src/ai_history/timeline.py` 及 `assets/images/`（同步登记 `assets/images/LICENSES.md`），然后运行 `uv run ai-history check --strict` 与单元测试验证。

## 许可说明

- **代码**：MIT License，见 [`LICENSE`](LICENSE)。
- **字体**：SIL OFL 1.1，见 [`assets/fonts/LICENSES.md`](assets/fonts/LICENSES.md)。
- **角色立绘**：CC BY-NC-SA 4.0（非商业性使用），见 [`assets/characters/README.md`](assets/characters/README.md)。
- **视觉素材**：各自受原始版权约束，见 [`assets/images/LICENSES.md`](assets/images/LICENSES.md)。
