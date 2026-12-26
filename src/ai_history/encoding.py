"""Unified FFmpeg encoding helpers for Bilibili 4K60 HDR10 (Rec.2100 PQ) and SDR (Rec.709) outputs."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from .assets import ffmpeg_bin
from .config import (
    BILIBILI_AUDIO_CHANNELS,
    BILIBILI_AUDIO_RATE,
    BILIBILI_VBV_BUFSIZE_KBPS,
    BILIBILI_VBV_MAXRATE_KBPS,
    HDR_MASTER_DISPLAY,
    HDR_MAX_CLL,
    HDR_PEAK_NITS,
    RenderSpec,
)

_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def resolve_codec(codec: str, spec: RenderSpec) -> str:
    """Resolve `auto` / `nvenc` aliases into a concrete encoder key matching HDR/SDR requirements."""
    if codec == "auto":
        return "x265" if spec.hdr else "x264"
    if codec == "nvenc":
        return "hevc_nvenc" if spec.hdr else "h264_nvenc"
    if spec.hdr and codec in ("x264", "h264_nvenc"):
        raise ValueError(
            "HDR10 (Bilibili HDR真彩) requires 10-bit HEVC encoding (`x265` or `hevc_nvenc`), "
            f"not `{codec}`. Omit `--codec` or pass `--sdr` for 8-bit H.264."
        )
    return codec


def video_filter_flags(spec: RenderSpec) -> list[str]:
    """Color-managed RGB -> YUV filter chain for HDR10 (Rec.2100 PQ 10-bit) or SDR (Rec.709 8-bit)."""
    if spec.hdr:
        # Exact color-managed sRGB/Rec.709 -> Rec.2020 SMPTE ST 2084 (PQ) 10-bit limited range
        vf = (
            f"zscale=pin=709:tin=iec61966-2-1:min=gbr:rin=full:"
            f"p=2020:t=smpte2084:m=2020_ncl:r=limited:npl={HDR_PEAK_NITS},"
            "format=yuv420p10le,setsar=1"
        )
        return ["-vf", vf]
    # Exact color-managed sRGB -> Rec.709 8-bit limited range
    vf = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1"
    return ["-vf", vf]


def video_enc_flags(codec: str, spec: RenderSpec, *, fast_crf: int | None = None) -> list[str]:
    """Return FFmpeg video encoding, CFR, GOP, and color metadata flags compliant with Bilibili."""
    enc = resolve_codec(codec, spec)
    gop = spec.fps * 2  # 2-second keyframe interval (Bilibili recommends <= 10s, optimal 2s)
    crf_x265 = 18 if fast_crf is None else fast_crf
    crf_x264 = 18 if fast_crf is None else fast_crf

    if spec.hdr:
        color_tags = [
            "-color_primaries", "bt2020",
            "-color_trc", "smpte2084",
            "-colorspace", "bt2020nc",
            "-color_range", "tv",
        ]
        if enc == "hevc_nvenc":
            return [
                "-c:v", "hevc_nvenc",
                "-profile:v", "main10",
                "-preset", "p5",
                "-rc", "vbr",
                "-cq", str(crf_x265),
                "-maxrate", f"{BILIBILI_VBV_MAXRATE_KBPS}k",
                "-bufsize", f"{BILIBILI_VBV_BUFSIZE_KBPS}k",
                "-fps_mode", "cfr", "-r", str(spec.fps),
                "-g", str(gop),
                "-video_track_timescale", str(spec.fps * 1000),
                "-pix_fmt", "p010le",
                *color_tags,
                "-tag:v", "hvc1",
            ]
        x265_params = (
            "hdr10=1:hdr10-opt=1:repeat-headers=1:aud=1:"
            "colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited:"
            f"master-display={HDR_MASTER_DISPLAY}:"
            f"max-cll={HDR_MAX_CLL}:"
            f"vbv-maxrate={BILIBILI_VBV_MAXRATE_KBPS}:vbv-bufsize={BILIBILI_VBV_BUFSIZE_KBPS}:"
            f"keyint={gop}:min-keyint={spec.fps}"
        )
        return [
            "-c:v", "libx265",
            "-profile:v", "main10",
            "-preset", "medium",
            "-crf", str(crf_x265),
            "-fps_mode", "cfr", "-r", str(spec.fps),
            "-video_track_timescale", str(spec.fps * 1000),
            "-pix_fmt", "yuv420p10le",
            *color_tags,
            "-x265-params", x265_params,
            "-tag:v", "hvc1",
        ]

    # SDR Rec.709 output
    color_tags = [
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-color_range", "tv",
    ]
    if enc == "hevc_nvenc":
        return [
            "-c:v", "hevc_nvenc", "-preset", "p5", "-cq", str(crf_x265),
            "-fps_mode", "cfr", "-r", str(spec.fps), "-g", str(gop),
            "-video_track_timescale", str(spec.fps * 1000),
            "-pix_fmt", "yuv420p", *color_tags, "-tag:v", "hvc1",
        ]
    if enc == "x265":
        return [
            "-c:v", "libx265", "-preset", "medium", "-crf", str(crf_x265),
            "-fps_mode", "cfr", "-r", str(spec.fps),
            "-video_track_timescale", str(spec.fps * 1000),
            "-pix_fmt", "yuv420p", *color_tags,
            "-x265-params", f"repeat-headers=1:aud=1:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited:keyint={gop}:min-keyint={spec.fps}",
            "-tag:v", "hvc1",
        ]
    if enc == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc", "-preset", "p5", "-cq", str(crf_x264),
            "-fps_mode", "cfr", "-r", str(spec.fps), "-g", str(gop),
            "-video_track_timescale", str(spec.fps * 1000),
            "-pix_fmt", "yuv420p", *color_tags,
        ]
    return [
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf_x264),
        "-fps_mode", "cfr", "-r", str(spec.fps), "-g", str(gop),
        "-video_track_timescale", str(spec.fps * 1000),
        "-pix_fmt", "yuv420p", *color_tags,
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
    ]


def container_copy_flags(codec: str, spec: RenderSpec) -> list[str]:
    """Muxing flags for stream-copy concatenation so MP4 tags, timescale & color metadata stay intact."""
    enc = resolve_codec(codec, spec)
    timescale = str(spec.fps * 1000)
    flags = ["-video_track_timescale", timescale, "-movie_timescale", timescale]
    if spec.hdr:
        flags.extend([
            "-color_primaries", "bt2020",
            "-color_trc", "smpte2084",
            "-colorspace", "bt2020nc",
            "-color_range", "tv",
        ])
    else:
        flags.extend([
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-colorspace", "bt709",
            "-color_range", "tv",
        ])
    if enc in ("x265", "hevc_nvenc"):
        flags.extend(["-tag:v", "hvc1"])
    flags.extend(["-movflags", "+faststart"])
    return flags


def concat_segments(
    parts: list[tuple[Path, int]], out_path: Path, list_path: Path, codec: str, spec: RenderSpec
) -> float:
    """Join (file, frame count) pairs without re-encoding and return the actual running time."""
    ff = ffmpeg_bin()
    frames = elapsed_us = 0
    with open(list_path, "w", encoding="utf-8") as fh:
        for path, count in parts:
            # MP4 container durations can be rounded to ms. FFconcat accepts microseconds.
            # Round cumulative boundaries so even long runs stay on the original frame grid.
            frames += count
            end_us = round(frames * 1_000_000 / spec.fps)
            escaped = path.resolve().as_posix().replace("'", "'\\''")
            fh.write(f"file '{escaped}'\nduration {end_us - elapsed_us}us\n")
            elapsed_us = end_us
    subprocess.run(
        [
            ff, "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c", "copy",
            *container_copy_flags(codec, spec),
            str(out_path),
        ],
        check=True,
    )
    return frames / spec.fps


def resolve_audio_inputs(audio: Path | list[Path] | None) -> list[Path]:
    """Expand a file, directory, or list of files into validated audio track paths."""
    if audio is None:
        return []
    raw = [audio] if isinstance(audio, Path) else list(audio)
    tracks: list[Path] = []
    for p in raw:
        if not p.exists():
            raise FileNotFoundError(f"Audio path not found: {p}")
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in _AUDIO_EXTS)
            if not found:
                raise FileNotFoundError(f"No supported audio files found in directory: {p}")
            tracks.extend(found)
        else:
            tracks.append(p)
    return tracks


def _probe_loudnorm_stats(ff: str, input_args: list[str], pre_filter: str) -> dict | None:
    """Pass 1 of EBU R128 loudnorm: measure integrated loudness for transparent linear normalization."""
    cmd = [
        ff, "-hide_banner", "-nostats", "-y",
        *input_args,
        "-af", f"{pre_filter},loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        return None
    m = _LOUDNORM_JSON_RE.search(res.stderr)
    if not m:
        return None
    try:
        stats = json.loads(m.group(0))
        # Reject -inf / NaN measurements (e.g., silent or ultra-short synthetic test tones)
        for key in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset"):
            val = float(stats[key])
            if not (-70.0 <= val <= 20.0):
                return None
        return stats
    except Exception:
        return None


def _build_bgm_filter_and_inputs(tracks: list[Path], rate: int, samples: int, fade_out: int) -> tuple[list[str], str, str]:
    """Build FFmpeg input flags and filter graph for single or multi-track crossfaded BGM."""
    fade_in = min(samples // 6, int(round(0.6 * rate))) if samples >= 4 * rate else 0
    if len(tracks) == 1:
        inp = ["-stream_loop", "-1", "-i", str(tracks[0])]
        src = "[1:a]"
        pre_chain = f"aresample={rate},atrim=end_sample={samples},asetpts=N/SR/TB"
        return inp, f"{src}{pre_chain}[bgm_raw]", pre_chain

    # Multi-track playlist: smooth 2.5s triangular crossfade between consecutive tracks, then loop & trim
    inp = []
    for p in tracks:
        inp.extend(["-i", str(p)])
    parts = [f"[{i + 1}:a]aresample={rate},aformat=channel_layouts=stereo[t{i}]" for i in range(len(tracks))]
    cur = "[t0]"
    for i in range(1, len(tracks)):
        nxt = f"[cf{i}]"
        parts.append(f"{cur}[t{i}]acrossfade=d=2.5:c1=tri:c2=tri{nxt}")
        cur = nxt
    parts.append(f"{cur}aloop=loop=-1:size=2147483647,atrim=end_sample={samples},asetpts=N/SR/TB[bgm_raw]")
    return inp, ";".join(parts), f"aresample={rate},atrim=end_sample={samples},asetpts=N/SR/TB"


def _format_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_chapter_entries(offset: float = 0.0) -> list[tuple[float, str]]:
    """Derive clean documentary chapter timestamps directly from the live timeline schedule."""
    from .timeline import BEATS, OVERVIEW

    anchors = [
        ("1943-12", "人工神经元与图灵测试"),
        ("1956-06-18", "达特茅斯会议、感知机与ELIZA"),
        ("1969-01-15", "单层感知机的局限与第一次AI寒冬"),
        ("1980-06", "专家系统、反向传播与第二次AI寒冬"),
        ("1992-05", "从TD-Gammon到深蓝"),
        ("1997-11-15", "LSTM、卷积网络与深度学习"),
        ("2012-10-13", "AlexNet、GAN与ResNet"),
        ("2016-03-15", "AlphaGo与扑克人机对决"),
        ("2017-06-12", "Transformer、AlphaGo Zero与BERT"),
        ("2020-05-28", "GPT-3、AlphaFold 2与图像生成"),
        ("2022-11-30", "ChatGPT上线：时间开始加速"),
        ("2023-03-14", "GPT-4、AlphaDev与Gemini"),
        ("2024-02-15", "Sora、GPT-4o与推理模型"),
        ("2024-10-09", "诺贝尔奖、操作电脑与MCP"),
        ("2025-01-20", "DeepSeek-R1、具身智能与三方图灵测试"),
        ("2025-05-20", "音画同步、奥数金牌水平与世界模型"),
        ("2025-09-04", "编程竞赛与软件工程智能体"),
        ("2026-01-28", "AlphaGenome、任务时长与春晚机器人"),
        ("2026-03-05", "电脑操作与模型安全测试"),
        ("2026-05-20", "单位距离反例、万亿参数与十项数学进展"),
        ("2026-09-08", "流体方程与722篇数学手稿"),
        ("2026-10-26", "杨-米尔斯理论、黎曼猜想与BSD秩猜想"),
    ]
    by_date = {bt["date"]: bt for bt in BEATS}
    entries: list[tuple[float, str]] = []
    if offset > 0.0:
        entries.append((0.0, "开场封面"))
    for idx, (d, title) in enumerate(anchors):
        bt = by_date.get(d)
        if bt is not None:
            t0 = 0.0 if (idx == 0 and offset == 0.0) else round(bt["open"] + offset, 3)
            entries.append((t0, title))
    entries.append((round(OVERVIEW[0] + offset, 3), "全片回顾与时间压缩"))
    return entries


def write_chapters_artifacts(
    duration: float,
    ffmeta_path: Path,
    txt_path: Path | None = None,
    *,
    offset: float = 0.0,
) -> Path:
    """Write FFmpeg ffmetadata chapter file and optional Bilibili-ready chapter list text."""
    entries = build_chapter_entries(offset=offset)
    lines = [";FFMETADATA1"]
    for i, (start, title) in enumerate(entries):
        end = entries[i + 1][0] if i + 1 < len(entries) else duration
        if end <= start:
            continue
        esc = title.replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\n", " ")
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={int(round(start * 1000))}",
            f"END={int(round(end * 1000))}",
            f"title={esc}",
        ])
    ffmeta_path.parent.mkdir(parents=True, exist_ok=True)
    ffmeta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if txt_path is not None:
        bili = []
        for start, title in entries:
            sec = int(round(start))
            bili.append(f"{sec // 60:02d}:{sec % 60:02d} {title}")
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text("\n".join(bili) + "\n", encoding="utf-8")
    return ffmeta_path


def write_srt_subtitles(srt_path: Path, *, offset: float = 0.0) -> Path:
    """Export synced Chinese SRT subtitles from BEATS, CUTSCENES, and CLOSING."""
    from .timeline import BEATS, CLOSING, CLOSING_TS, CUTSCENES, FADE, INTRO_DUR, QUESTION_T, STOP

    cues: list[tuple[float, float, str]] = [(0.1 + offset, INTRO_DUR + offset, "一条线，看懂AI的八十余年")]
    for bt in BEATS:
        body = bt["desc"]
        if bt.get("story"):
            body = f"{body}\n{bt['story']}"
        cues.append((bt["open"] + offset, bt["close"] + offset, f"{bt['title']}\n{body}"))
    cues.append((STOP[0] + offset, STOP[1] + offset, "时间，开始加速了。"))
    for cs in CUTSCENES:
        cues.append((cs["t0"] + offset, cs["t1"] + offset, cs["title"]))
    for i, (lhs, rhs) in enumerate(CLOSING):
        t0 = CLOSING_TS[i] + offset
        t1 = (CLOSING_TS[i + 1] if i + 1 < len(CLOSING) else QUESTION_T) + offset
        cues.append((t0, t1, f"{lhs}：{rhs}"))
    cues.append((QUESTION_T + offset, FADE[0] + offset, "下一次，还要多久？"))
    cues.sort(key=lambda item: item[0])

    blocks = []
    for idx, (t0, t1, txt) in enumerate(cues, start=1):
        if t1 <= t0 + 0.05:
            continue
        blocks.append(f"{idx}\n{_format_srt_time(t0)} --> {_format_srt_time(t1)}\n{txt}\n")
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text("\n".join(blocks), encoding="utf-8")
    return srt_path


def mux_optional_audio(
    video: Path,
    final: Path,
    dur: float,
    audio: Path | list[Path] | None,
    codec: str,
    spec: RenderSpec,
    audio_bitrate: str = "320k",
    *,
    sfx_wav: Path | None = None,
    chapters_meta: Path | None = None,
) -> None:
    """Attach optional BGM (2-pass linear -14 LUFS loudnorm, single/multi-track/directory),
    optional offline SFX track, and optional MP4 native chapter metadata."""
    tracks = resolve_audio_inputs(audio)
    ff = ffmpeg_bin()

    if not tracks and sfx_wav is None:
        if chapters_meta is not None and chapters_meta.exists():
            subprocess.run(
                [
                    ff, "-loglevel", "error", "-y",
                    "-i", str(video),
                    "-i", str(chapters_meta),
                    "-map", "0:v:0",
                    "-map_metadata", "1",
                    "-map_chapters", "1",
                    "-c:v", "copy",
                    *container_copy_flags(codec, spec),
                    str(final),
                ],
                check=True,
            )
            if video != final and video.exists():
                video.unlink()
            return
        if video != final:
            shutil.move(str(video), str(final))
        return

    rate = int(BILIBILI_AUDIO_RATE)
    samples = round(dur * rate)
    fade_out = min(samples, 3 * rate)
    fade_in = min(samples // 6, int(round(0.6 * rate))) if samples >= 4 * rate else 0

    meta_args: list[str] = []
    meta_map: list[str] = []

    if not tracks and sfx_wav is not None:
        # SFX-only audio track
        inputs = ["-i", str(video), "-i", str(sfx_wav)]
        if chapters_meta is not None and chapters_meta.exists():
            inputs.extend(["-i", str(chapters_meta)])
            meta_map = ["-map_metadata", "2", "-map_chapters", "2"]
        af = f"aresample={rate},atrim=end_sample={samples},asetpts=N/SR/TB"
        subprocess.run(
            [
                ff, "-loglevel", "error", "-y",
                *inputs,
                "-map", "0:v:0", "-map", "1:a:0",
                *meta_map,
                "-c:v", "copy",
                "-af", af,
                "-c:a", "aac",
                "-b:a", audio_bitrate,
                "-ar", BILIBILI_AUDIO_RATE,
                "-ac", BILIBILI_AUDIO_CHANNELS,
                *container_copy_flags(codec, spec),
                str(final),
            ],
            check=True,
        )
        if video != final and video.exists():
            video.unlink()
        return

    # Single or multi-track BGM with 2-pass linear loudnorm (safe fallback to 1-pass for tiny clips)
    if len(tracks) == 1:
        bgm_in = ["-stream_loop", "-1", "-i", str(tracks[0])]
        pre = f"aresample={rate},atrim=end_sample={samples},asetpts=N/SR/TB"
        stats = _probe_loudnorm_stats(ff, bgm_in, pre)
        if stats is not None:
            ln = (
                f"loudnorm=I=-14:TP=-1.5:LRA=11:linear=true:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}"
            )
        else:
            ln = "loudnorm=I=-14:TP=-1.5:LRA=11"
        fades = []
        if fade_in > 0:
            fades.append(f"afade=t=in:ss=0:ns={fade_in}")
        fades.append(f"afade=t=out:ss={samples - fade_out}:ns={fade_out}")
        bgm_chain = f"[1:a]{ln},aresample={rate},atrim=end_sample={samples},asetpts=N/SR/TB,{','.join(fades)}[bgm]"
        sfx_idx = 2
    else:
        bgm_in, build_raw, _ = _build_bgm_filter_and_inputs(tracks, rate, samples, fade_out)
        fades = []
        if fade_in > 0:
            fades.append(f"afade=t=in:ss=0:ns={fade_in}")
        fades.append(f"afade=t=out:ss={samples - fade_out}:ns={fade_out}")
        bgm_chain = (
            f"{build_raw};"
            f"[bgm_raw]loudnorm=I=-14:TP=-1.5:LRA=11,aresample={rate},"
            f"atrim=end_sample={samples},asetpts=N/SR/TB,{','.join(fades)}[bgm]"
        )
        sfx_idx = 1 + len(tracks)

    inputs = ["-i", str(video), *bgm_in]
    if sfx_wav is not None:
        inputs.extend(["-i", str(sfx_wav)])
        meta_idx = sfx_idx + 1
        fc = (
            f"{bgm_chain};"
            f"[bgm]volume=-1.5dB[b];"
            f"[{sfx_idx}:a]aresample={rate},atrim=end_sample={samples},asetpts=N/SR/TB,volume=-5dB[s];"
            f"[b][s]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[aout]"
        )
    else:
        meta_idx = sfx_idx
        fc = f"{bgm_chain};[bgm]anull[aout]"

    if chapters_meta is not None and chapters_meta.exists():
        inputs.extend(["-i", str(chapters_meta)])
        meta_args = ["-map_metadata", str(meta_idx), "-map_chapters", str(meta_idx)]

    subprocess.run(
        [
            ff, "-loglevel", "error", "-y",
            *inputs,
            "-filter_complex", fc,
            "-map", "0:v:0", "-map", "[aout]",
            *meta_args,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", audio_bitrate,
            "-ar", BILIBILI_AUDIO_RATE,
            "-ac", BILIBILI_AUDIO_CHANNELS,
            *container_copy_flags(codec, spec),
            str(final),
        ],
        check=True,
    )
    if video != final and video.exists():
        video.unlink()
