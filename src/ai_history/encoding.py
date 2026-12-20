"""Unified FFmpeg encoding helpers for Bilibili 4K60 HDR10 (Rec.2100 PQ) and SDR (Rec.709) outputs."""

from __future__ import annotations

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


def mux_optional_audio(
    video: Path,
    final: Path,
    dur: float,
    audio: Path | None,
    codec: str,
    spec: RenderSpec,
    audio_bitrate: str = "320k",
) -> None:
    """Attach a user-supplied music track (Bilibili-compliant AAC stereo 48 kHz, -14 LUFS), or keep silent."""
    if audio is None:
        if video != final:
            shutil.move(str(video), str(final))
        return
    if not audio.exists():
        raise FileNotFoundError(f"Audio file not found: {audio}")
    ff = ffmpeg_bin()
    rate = int(BILIBILI_AUDIO_RATE)
    samples = round(dur * rate)
    fade = min(samples, 3 * rate)
    # Limit only the looping audio. Rebuild timestamps after loudnorm's variable-size buffers.
    filters = (
        f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample={rate},atrim=end_sample={samples},"
        f"asetpts=N/SR/TB,afade=t=out:ss={samples - fade}:ns={fade}"
    )
    subprocess.run(
        [
            ff, "-loglevel", "error", "-y",
            "-i", str(video),
            "-stream_loop", "-1", "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-af", filters,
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
