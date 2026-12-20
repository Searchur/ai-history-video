"""Unified CLI for the AI History procedural video renderer."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .assets import audit_assets, ffmpeg_bin
from .coldopen import build_cold_open
from .config import COVER_DIR, OUTPUT_DIR, RenderSpec, ensure_dirs
from .data_loader import STORY_END_DATE, STORY_START_YEAR
from .renderer import frame_bytes, render_cover, render_frame
from .timeline import BEATS, DURATION, data, story


def _enc_flags(codec: str) -> list[str]:
    if codec == "nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "18", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]


def _render_chunk(args: tuple) -> str:
    a, b, path, orient, res, show_claude, codec = args
    spec = RenderSpec(orient=orient, res=res, show_claude=show_claude)
    n0, n1 = int(round(a * spec.fps)), int(round(b * spec.fps))
    cmd = [
        ffmpeg_bin(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{spec.w}x{spec.h}", "-r", str(spec.fps), "-i", "-",
        *_enc_flags(codec), path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for n in range(n0, n1):
        p.stdin.write(frame_bytes(n / spec.fps, spec))
    p.stdin.close()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"Chunk encode failed ({p.returncode}) for {path}")
    return path


def _mux_optional_audio(video: Path, final: Path, dur: float, audio: Path | None) -> None:
    """Attach a user-supplied music track (auto-looped, faded out, -14 LUFS), or keep video silent."""
    if audio is None:
        if video != final:
            shutil.move(str(video), str(final))
        return
    if not audio.exists():
        raise FileNotFoundError(f"Audio file not found: {audio}")
    ff = ffmpeg_bin()
    fade_st = max(0.0, dur - 3.0)
    subprocess.run(
        [
            ff, "-loglevel", "error", "-y",
            "-i", str(video),
            "-stream_loop", "-1", "-i", str(audio),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy",
            "-af", f"afade=t=out:st={fade_st:.2f}:d=3,loudnorm=I=-14:TP=-1.5:LRA=11",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-t", f"{dur:.3f}", "-movflags", "+faststart", str(final),
        ],
        check=True,
    )
    if video != final and video.exists():
        video.unlink()


def cmd_check(strict: bool = False) -> None:
    d = data()
    audit = audit_assets()

    print(
        f"Timeline: {STORY_START_YEAR} -> {STORY_END_DATE.isoformat()} | "
        f"Milestones: {len(d['rows'])} | Main scenes: {len(BEATS)} | Duration: {DURATION:.2f}s"
    )
    print(f"FFmpeg: {ffmpeg_bin()}")
    print(
        f"Data files: {audit['data_total'] - len(audit['data_missing'])}/{audit['data_total']} | "
        f"Portraits: {audit['claude_total'] - len(audit['claude_issues'])}/{audit['claude_total']} | "
        f"Visual assets: {audit['images_total'] - len(audit['image_issues'])}/{audit['images_total']}"
    )
    if audit["data_missing"]:
        print("Missing data files:", ", ".join(audit["data_missing"]))
    if audit["claude_issues"]:
        print("Portrait issues:", audit["claude_issues"])
    if audit["image_issues"]:
        print("Visual asset issues:")
        for rel, reason in sorted(audit["image_issues"].items()):
            print(f"  - {rel}: {reason}")

    print("-" * 92)
    for bt in BEATS:
        need = 1.0 + sum(1 for ch in bt["title"] + bt["desc"] if "\u4e00" <= ch <= "\u9fff") / 5
        show = bt["close"] - bt["open"]
        cl = f" [Claude:{bt['claude']}]" if bt.get("claude") else ""
        print(
            f"{bt['at']:8.2f}s  {bt['year']:9.3f}  win {show:4.1f}s (read {need:4.1f}s)  {bt['title']}{cl}"
        )
    print(f"Check complete: {len(BEATS)} scenes, offline assets {'ALL OK' if audit['ok'] else 'INCOMPLETE'}.")
    if strict and not audit["ok"]:
        sys.exit(1)


def cmd_snap(times: list[float], spec: RenderSpec) -> None:
    d = OUTPUT_DIR / f"snaps_{spec.orient}_{spec.res}"
    d.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for t in times:
        s = render_frame(t, spec)
        p = d / f"t{t:07.2f}.png"
        s.write_to_png(str(p))
        im = Image.open(p).convert("RGB")
        im.thumbnail((640, 360) if spec.orient == "landscape" else (360, 640))
        thumbs.append((t, im))
        print(f"Saved {p} ({spec.w}x{spec.h})")
    if len(thumbs) > 1:
        cols = min(4, len(thumbs))
        rows = (len(thumbs) + cols - 1) // cols
        cw, ch = (650, 390) if spec.orient == "landscape" else (370, 670)
        sheet = Image.new("RGB", (cols * cw, rows * ch), (22, 20, 18))
        dr = ImageDraw.Draw(sheet)
        for i, (t, im) in enumerate(thumbs):
            x, y = (i % cols) * cw + 5, (i // cols) * ch + 5
            sheet.paste(im, (x, y))
            dr.text((x + 6, y + ch - 26), f"{t:.2f}s  ({story(t):.3f})", fill=(235, 225, 205))
        cs = d / "contact.png"
        sheet.save(cs)
        print(f"Contact sheet: {cs}")


def cmd_render(a: float, b: float, jobs: int, name: str, spec: RenderSpec, codec: str, audio: Path | None = None) -> Path:
    ff = ffmpeg_bin()
    t0 = time.time()
    chunks_dir = OUTPUT_DIR / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    step = max(2.0, (b - a) / jobs)
    edges = list(np.arange(a, b, step)) + [b]
    if edges[-1] - edges[-2] < 0.1 and len(edges) > 2:
        edges.pop(-2)
    tasks = [
        (
            float(edges[i]),
            float(edges[i + 1]),
            str(chunks_dir / f"{name}_{i:03d}.mp4"),
            spec.orient,
            spec.res,
            spec.show_claude,
            codec,
        )
        for i in range(len(edges) - 1)
    ]
    print(f"Rendering {b - a:.2f}s at {spec.w}x{spec.h}@{spec.fps}fps ({len(tasks)} chunks, {jobs} workers, {codec})...")
    with Pool(jobs) as pool:
        parts = pool.map(_render_chunk, tasks)

    lst = chunks_dir / f"{name}.txt"
    with open(lst, "w", encoding="utf-8") as fh:
        for p in parts:
            fh.write(f"file '{Path(p).as_posix()}'\n")
    video = OUTPUT_DIR / f"{name}_video.mp4"
    subprocess.run(
        [ff, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(video)],
        check=True,
    )
    final = OUTPUT_DIR / f"{name}.mp4"
    _mux_optional_audio(video, final, b - a, audio)
    print(f"Rendered {final} in {time.time() - t0:.1f}s")
    return final


def cmd_assemble(
    name: str,
    jobs: int,
    spec: RenderSpec,
    codec: str,
    audio: Path | None = None,
    cold_open: bool = True,
) -> Path:
    """Full end-to-end assembly: cover + optional cold open + body -> MP4 (silent or with custom --audio)."""
    ff = ffmpeg_bin()
    COVER_DIR.mkdir(parents=True, exist_ok=True)
    cover_path = COVER_DIR / f"cover_{spec.orient}_{spec.res}.jpg"
    render_cover(cover_path, spec)
    print(f"Cover: {cover_path}")

    body_name = f"{name}_body"
    body_mp4 = cmd_render(0.0, DURATION, jobs, body_name, spec, codec, audio=None)
    final_mp4 = OUTPUT_DIR / f"{name}.mp4"

    if not cold_open:
        _mux_optional_audio(body_mp4, final_mp4, DURATION, audio)
        print(f"Final video: {final_mp4}")
        return final_mp4

    cold_mp4 = OUTPUT_DIR / f"{name}_coldopen.mp4"
    _, cold_len = build_cold_open(cover_path, spec.w, spec.h, cold_mp4)

    body_start = 41 / 30.0
    total_dur = cold_len + max(0.0, DURATION - body_start)
    joined_video = OUTPUT_DIR / f"{name}_joined.mp4"
    subprocess.run(
        [
            ff, "-loglevel", "error", "-y",
            "-i", str(cold_mp4),
            "-ss", f"{body_start:.6f}", "-i", str(body_mp4),
            "-filter_complex",
            "[0:v]fps=30,format=yuv420p,setsar=1[v0];"
            "[1:v]fps=30,format=yuv420p,setsar=1[v1];"
            "[v0][v1]concat=n=2:v=1:a=0[v]",
            "-map", "[v]",
            *_enc_flags(codec),
            "-movflags", "+faststart", str(joined_video),
        ],
        check=True,
    )
    _mux_optional_audio(joined_video, final_mp4, total_dur, audio)
    print(f"Final video: {final_mp4} ({total_dur:.2f}s, {'with audio: ' + audio.name if audio else 'silent - ready for any music'})")
    return final_mp4


def main() -> None:
    ensure_dirs()
    ap = argparse.ArgumentParser(
        prog="ai-history",
        description="Procedural 4K video renderer for AI History (1943–present)",
    )
    ap.add_argument("--orient", choices=["landscape", "portrait"], default="landscape")
    ap.add_argument("--res", choices=["4k", "1080p", "720p"], default="4k")
    ap.add_argument("--no-claude", action="store_true", help="Hide character portraits and display archival photos instead")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Validate local data, visual assets, and timeline scenes")
    p_chk.add_argument("--strict", action="store_true", help="Exit with code 1 if any asset is missing or invalid")

    p_snap = sub.add_parser("snap", help="Render sample frames and a contact sheet")
    p_snap.add_argument("times", type=float, nargs="+")

    p_cov = sub.add_parser("cover", help="Render a cover image")
    p_cov.add_argument("--out", default=None)

    p_ren = sub.add_parser("render", help="Render a time range to MP4 (silent by default, or add --audio)")
    p_ren.add_argument("a", type=float, nargs="?", default=0.0)
    p_ren.add_argument("b", type=float, nargs="?", default=DURATION)
    p_ren.add_argument("--jobs", type=int, default=max(2, min(12, (os.cpu_count() or 8) - 2)))
    p_ren.add_argument("--name", default="ai_history_body")
    p_ren.add_argument("--codec", choices=["x264", "nvenc"], default="x264")
    p_ren.add_argument("--audio", type=Path, default=None, help="Optional music file (mp3/wav/m4a/flac/ogg) to mix into the video")

    p_asm = sub.add_parser("assemble", help="Full pipeline: cover + cold open + body -> final MP4")
    p_asm.add_argument("--jobs", type=int, default=max(2, min(12, (os.cpu_count() or 8) - 2)))
    p_asm.add_argument("--name", default="ai_history_4k")
    p_asm.add_argument("--codec", choices=["x264", "nvenc"], default="x264")
    p_asm.add_argument("--audio", type=Path, default=None, help="Optional music file (mp3/wav/m4a/flac/ogg) to mix into the video")
    p_asm.add_argument("--no-coldopen", action="store_true", help="Skip the 3s cover intro clip")

    args = ap.parse_args()
    spec = RenderSpec(orient=args.orient, res=args.res, show_claude=not args.no_claude)

    if args.cmd == "check":
        cmd_check(strict=args.strict)
    elif args.cmd == "snap":
        cmd_snap(args.times, spec)
    elif args.cmd == "cover":
        out = Path(args.out) if args.out else COVER_DIR / f"cover_{spec.orient}_{spec.res}.jpg"
        render_cover(out, spec)
        print(f"Saved cover: {out}")
    elif args.cmd == "render":
        cmd_render(args.a, args.b, args.jobs, args.name, spec, args.codec, audio=args.audio)
    elif args.cmd == "assemble":
        cmd_assemble(args.name, args.jobs, spec, args.codec, audio=args.audio, cold_open=not args.no_coldopen)


if __name__ == "__main__":
    main()
