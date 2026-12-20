# 字体资产来源与授权清单（`assets/fonts/`）

本目录预置项目渲染所需的全部 **4 个** 开源字体文件，随仓库一起打包，并由 `src/ai_history/fonts.py` 在进程内自动直接加载到 Cairo（Windows DirectWrite / macOS CoreText / Linux Fontconfig），**无需安装到系统字体目录，也无需在构建或渲染时联网下载**。

| 文件 | 字体家族 | 用途 | 许可 | 来源 |
|---|---|---|---|---|
| `NotoSerifSC-VF.ttf` | Noto Serif SC（思源宋体可变字体，含 Regular 400 / Bold 700 等全部字重） | 全部中文标题、正文、年份时钟与图注 | SIL Open Font License 1.1 | Google Fonts / Adobe ([`notofonts/noto-cjk`](https://github.com/notofonts/noto-cjk)) |
| `STIXTwoText-Regular.ttf` | STIX Two Text (Regular) | 英文与拉丁学术标题、日期及手稿墙 | SIL Open Font License 1.1 | STI Pub Companies ([`stipub/stixfonts`](https://github.com/stipub/stixfonts), v2.13b171) |
| `STIXTwoText-Bold.ttf` | STIX Two Text (Bold) | 拉丁粗体标题与高亮 | SIL Open Font License 1.1 | STI Pub Companies ([`stipub/stixfonts`](https://github.com/stipub/stixfonts), v2.13b171) |
| `STIXTwoMath-Regular.ttf` | STIX Two Math (Regular) | 全部背景与手稿墙数学公式及 Unicode 数学符号（`∂ ∇ ⊙ ∗ ‖ ℚ ∈ ½ ζ Δ μ ν ≠` 等） | SIL Open Font License 1.1 | STI Pub Companies ([`stipub/stixfonts`](https://github.com/stipub/stixfonts), v2.13b171) |

## 许可说明

上述字体均遵循 **SIL Open Font License (OFL) Version 1.1**，允许随本开源仓库自由分发、嵌入与用于非商业及商业视频渲染输出；保留原始字体名称与版权声明即可。
