"""Unified CLI for the AI History procedural video renderer (Bilibili 4K60 HDR10 & 720p30 test)."""

from __future__ import annotations

import argparse
import datetime
import os
import re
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
from .config import OUTPUT_DIR, PROFILES, RenderSpec, ensure_dirs
from .data_loader import STORY_END_DATE, STORY_START_YEAR
from .encoding import (
    concat_segments,
    mux_optional_audio,
    resolve_codec,
    video_enc_flags,
    video_filter_flags,
    write_chapters_artifacts,
    write_srt_subtitles,
)
from .fonts import ensure_fonts_loaded

_TIMESTAMP_SUFFIX_RE = re.compile(r"_(?:\d{8}_\d{6}|\d{8}|\d{4}-\d{2}-\d{2})$")


def dated_stem(name: str, *, date_tag: str | None = None, no_date: bool = False) -> str:
    """Append `_YYYYMMDD_HHMMSS` to an output stem unless disabled or already timestamped."""
    stem = name[:-4] if name.lower().endswith((".mp4", ".jpg", ".png")) else name
    if no_date:
        return stem
    tag = date_tag or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if _TIMESTAMP_SUFFIX_RE.search(stem):
        return stem
    return f"{stem}_{tag}"


def unique_output_path(path: Path) -> Path:
    """Guarantee a newly rendered file NEVER overwrites an existing output file."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    idx = 1
    while True:
        cand = path.with_name(f"{stem}_{idx:02d}{suffix}")
        if not cand.exists():
            return cand
        idx += 1


def _render_chunk(args: tuple) -> tuple[int, Path, int]:
    idx, n0, n1, path, orient, res, fps, hdr, show_characters, codec = args
    ensure_fonts_loaded()
    from .renderer import frame_bytes

    spec = RenderSpec(orient=orient, res=res, fps=fps, hdr=hdr, show_characters=show_characters)
    cmd = [
        ffmpeg_bin(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{spec.w}x{spec.h}", "-r", str(spec.fps), "-i", "-",
        *video_filter_flags(spec),
        *video_enc_flags(codec, spec),
        path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    for n in range(n0, n1):
        p.stdin.write(frame_bytes(n / spec.fps, spec))
    p.stdin.close()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"Chunk encode failed ({p.returncode}) for {path}")
    return idx, Path(path), n1 - n0


def _render_chunks(
    a: float, b: float, jobs: int, stem: str, spec: RenderSpec, codec: str
) -> tuple[list[tuple[Path, int]], Path]:
    # Split on exact frame boundaries so chunks concatenate seamlessly with zero frame drift
    n_start = int(round(a * spec.fps))
    n_end = int(round(b * spec.fps))
    total_frames = n_end - n_start
    if total_frames < 1:
        raise ValueError("Render range must contain at least one frame")
    chunks_dir = OUTPUT_DIR / "chunks" / stem
    chunks_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = max(1, min(jobs, total_frames // max(1, spec.fps * 2) or 1))
    edges = [n_start + round(i * total_frames / n_chunks) for i in range(n_chunks + 1)]
    tasks = [
        (
            i,
            edges[i],
            edges[i + 1],
            str(chunks_dir / f"part_{i:03d}.mp4"),
            spec.orient,
            spec.res,
            spec.fps,
            spec.hdr,
            spec.show_characters,
            codec,
        )
        for i in range(n_chunks)
        if edges[i + 1] > edges[i]
    ]
    enc = resolve_codec(codec, spec)
    dr_label = "HDR10 (Rec.2100 PQ 10-bit)" if spec.hdr else "SDR (Rec.709 8-bit)"
    print(
        f"Rendering {total_frames / spec.fps:.2f}s ({total_frames} frames) at "
        f"{spec.w}x{spec.h}@{spec.fps}fps {dr_label} ({len(tasks)} chunks, {jobs} workers, {enc})...",
        flush=True,
    )
    t_start = time.time()
    done_results: list[tuple[int, Path, int]] = []
    done_frames = 0
    if len(tasks) == 1 or jobs <= 1:
        for t_item in tasks:
            res_item = _render_chunk(t_item)
            done_results.append(res_item)
            done_frames += res_item[2]
    else:
        with Pool(min(jobs, len(tasks))) as pool:
            for res_item in pool.imap_unordered(_render_chunk, tasks):
                done_results.append(res_item)
                done_frames += res_item[2]
                elapsed = time.time() - t_start
                pct = 100.0 * done_frames / total_frames
                eta = elapsed * (total_frames - done_frames) / max(1, done_frames)
                print(
                    f"  Progress: {len(done_results)}/{len(tasks)} chunks "
                    f"({pct:5.1f}%, {elapsed:5.1f}s elapsed, ETA {eta:5.1f}s)",
                    flush=True,
                )
    done_results.sort(key=lambda item: item[0])
    parts = [(p, cnt) for _, p, cnt in done_results]
    return parts, chunks_dir


def cmd_check(strict: bool = False) -> None:
    ensure_fonts_loaded()
    from .timeline import BEATS, CUTSCENES, DURATION, EXCUSE, PACE_SPEED, WALL, data

    d = data()
    audit = audit_assets()

    print(
        f"Timeline: {STORY_START_YEAR} -> {STORY_END_DATE.isoformat()} | Pace: {PACE_SPEED:.2f}x | "
        f"Milestones: {len(d['rows'])} | Main scenes: {len(BEATS)} | Cutscenes: {len(CUTSCENES)} | Duration: {DURATION:.2f}s"
    )
    print(f"October manuscript catalogue: {WALL[0]:.2f}s -> {EXCUSE[1]:.2f}s")
    print(f"FFmpeg: {ffmpeg_bin()}")
    print(
        "Profiles: release = 3840x2160 @ 60fps HDR10 HEVC Main10 (Bilibili HDR真彩) | "
        "test = 1280x720 @ 30fps SDR H.264"
    )
    char_mode = f"{audit['char_present']}/{audit['char_total']} PNGs" + (
        " (diagrams remain visible without portraits)" if audit["char_present"] < audit["char_total"] else ""
    )
    print(
        f"Data files: {audit['data_total'] - len(audit['data_missing'])}/{audit['data_total']} | "
        f"Bundled fonts: {audit['fonts_total'] - len(audit['font_issues'])}/{audit['fonts_total']} | "
        f"Character sprites: {char_mode} | "
        f"Visual assets: {audit['images_total'] - len(audit['image_issues'])}/{audit['images_total']}"
    )
    if audit["data_missing"]:
        print("Missing data files:", ", ".join(audit["data_missing"]))
    if audit["font_issues"]:
        print("Bundled font issues:", audit["font_issues"])
    if audit["char_issues"]:
        print("Invalid character sprites:", audit["char_issues"])
    if audit["image_issues"]:
        print("Visual asset issues:")
        for rel, reason in sorted(audit["image_issues"].items()):
            print(f"  - {rel}: {reason}")

    print("-" * 92)
    for bt in BEATS:
        need = 1.0 + sum(1 for ch in bt["title"] + bt["desc"] if "\u4e00" <= ch <= "\u9fff") / 5
        show = bt["close"] - bt["open"]
        print(f"{bt['at']:8.2f}s  {bt['date']:>10}  win {show:4.1f}s (core {need:4.1f}s)  {bt['title']}")
    print("-" * 92)
    for cs in CUTSCENES:
        print(f"  [Cutscene] {cs['t0']:7.2f}s -> {cs['t1']:7.2f}s  ({cs['kind']})  {cs['title']}")
    print(f"Check complete: {len(BEATS)} scenes, {len(CUTSCENES)} cutscenes, offline assets {'ALL OK' if audit['ok'] else 'INCOMPLETE'}.")
    if strict and not audit["ok"]:
        raise SystemExit(1)


def cmd_snap(times: list[float], spec: RenderSpec) -> None:
    ensure_fonts_loaded()
    from .renderer import render_frame
    from .timeline import story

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


def cmd_render(
    a: float,
    b: float,
    jobs: int,
    stem: str,
    spec: RenderSpec,
    codec: str,
    *,
    audio: list[Path] | None = None,
    audio_bitrate: str = "320k",
    sfx: bool = False,
    chapters: bool = False,
    srt: bool = False,
    keep_temp: bool = False,
) -> Path:
    t0 = time.time()
    final = unique_output_path(OUTPUT_DIR / f"{stem}.mp4")
    stem_u = final.stem
    parts, chunks_dir = _render_chunks(a, b, jobs, stem_u, spec, codec)
    video = OUTPUT_DIR / f"{stem_u}_video.mp4"
    duration = concat_segments(parts, video, chunks_dir / "concat.txt", codec, spec)

    sfx_wav = None
    if sfx:
        from .sfx import synthesize_sfx

        sfx_wav = synthesize_sfx(chunks_dir / "sfx.wav", duration, offset=0.0, time_start=a)

    meta_path = None
    if chapters and a <= 0.01:
        chap_txt = unique_output_path(OUTPUT_DIR / f"chapters_{stem_u}.txt")
        meta_path = write_chapters_artifacts(duration, chunks_dir / "chapters.ffmeta", chap_txt, offset=0.0)
        print(f"Chapters: {chap_txt}")
    if srt and a <= 0.01:
        srt_path = unique_output_path(OUTPUT_DIR / f"{stem_u}.srt")
        write_srt_subtitles(srt_path, offset=0.0)
        print(f"Subtitles: {srt_path}")

    mux_optional_audio(
        video,
        final,
        duration,
        audio,
        codec,
        spec,
        audio_bitrate=audio_bitrate,
        sfx_wav=sfx_wav,
        chapters_meta=meta_path,
    )
    if not keep_temp:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        try:
            chunks_dir.parent.rmdir()
        except OSError:
            pass
    print(f"Rendered {final} in {time.time() - t0:.1f}s")
    return final


def cmd_assemble(
    stem: str,
    jobs: int,
    spec: RenderSpec,
    codec: str,
    *,
    audio: list[Path] | None = None,
    audio_bitrate: str = "320k",
    sfx: bool = False,
    srt: bool = False,
    cold_open: bool = False,
    keep_temp: bool = False,
) -> Path:
    """Full end-to-end assembly: cover + chapters + optional cold open/SFX/SRT -> non-overwriting MP4."""
    t0 = time.time()
    ensure_fonts_loaded()
    from .renderer import render_cover
    from .timeline import DURATION

    final_mp4 = unique_output_path(OUTPUT_DIR / f"{stem}.mp4")
    stem_u = final_mp4.stem

    # Always output cover image cleanly into OUTPUT_DIR (non-overwriting!)
    cover_path = unique_output_path(OUTPUT_DIR / f"cover_{stem_u}.jpg")
    render_cover(cover_path, spec)
    print(f"Cover: {cover_path}")

    if not cold_open:
        return cmd_render(
            0.0,
            DURATION,
            jobs,
            stem_u,
            spec,
            codec,
            audio=audio,
            audio_bitrate=audio_bitrate,
            sfx=sfx,
            chapters=True,
            srt=srt,
            keep_temp=keep_temp,
        )

    body_start = 0.0
    parts, chunks_dir = _render_chunks(body_start, DURATION, jobs, stem_u, spec, codec)
    cold_mp4 = chunks_dir / "coldopen.mp4"
    _, cold_len = build_cold_open(cover_path, spec, cold_mp4, codec=codec)

    joined_video = OUTPUT_DIR / f"{stem_u}_video.mp4"
    intro = (cold_mp4, round(cold_len * spec.fps))
    total_dur = concat_segments([intro, *parts], joined_video, chunks_dir / "concat.txt", codec, spec)

    sfx_wav = None
    if sfx:
        from .sfx import synthesize_sfx

        sfx_wav = synthesize_sfx(chunks_dir / "sfx.wav", total_dur, offset=cold_len, time_start=0.0)

    chap_txt = unique_output_path(OUTPUT_DIR / f"chapters_{stem_u}.txt")
    meta_path = write_chapters_artifacts(total_dur, chunks_dir / "chapters.ffmeta", chap_txt, offset=cold_len)
    print(f"Chapters: {chap_txt}")
    if srt:
        srt_path = unique_output_path(OUTPUT_DIR / f"{stem_u}.srt")
        write_srt_subtitles(srt_path, offset=cold_len)
        print(f"Subtitles: {srt_path}")

    mux_optional_audio(
        joined_video,
        final_mp4,
        total_dur,
        audio,
        codec,
        spec,
        audio_bitrate=audio_bitrate,
        sfx_wav=sfx_wav,
        chapters_meta=meta_path,
    )

    if not keep_temp:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        try:
            chunks_dir.parent.rmdir()
        except OSError:
            pass

    dr_label = "HDR10" if spec.hdr else "SDR"
    audio_parts = []
    if audio:
        audio_parts.append("+".join(p.name for p in audio))
    if sfx:
        audio_parts.append("SFX")
    audio_desc = f"with {' + '.join(audio_parts)} ({audio_bitrate} AAC)" if audio_parts else "silent - ready for any music"
    print(
        f"Final video: {final_mp4} "
        f"({spec.w}x{spec.h}@{spec.fps}fps {dr_label}, {total_dur:.2f}s, {audio_desc}) "
        f"in {time.time() - t0:.1f}s"
    )
    return final_mp4


def _preparse_pace(argv: list[str]) -> None:
    """Apply `--pace <float>` into AI_HISTORY_PACE before importing `timeline` (propagates to workers)."""
    for i, tok in enumerate(argv):
        if tok == "--pace" and i + 1 < len(argv):
            val = float(argv[i + 1])
            if val <= 0:
                raise SystemExit("--pace must be positive")
            os.environ["AI_HISTORY_PACE"] = str(val)
            return
        if tok.startswith("--pace="):
            val = float(tok.split("=", 1)[1])
            if val <= 0:
                raise SystemExit("--pace must be positive")
            os.environ["AI_HISTORY_PACE"] = str(val)
            return


def main() -> None:
    # Redirected Windows terminals may default to GBK, which lacks e.g. ő.
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    _preparse_pace(sys.argv[1:])
    from .renderer import render_cover
    from .timeline import DURATION

    ensure_dirs()
    ap = argparse.ArgumentParser(
        prog="ai-history",
        description="Procedural 4K 60fps HDR10 video renderer for AI History (1943–present)",
    )
    ap.add_argument(
        "--profile",
        choices=["release", "test"],
        default="release",
        help="Preset profile: `release` = Bilibili 4K 60fps HDR10 (default), `test` = 720p 30fps SDR",
    )
    ap.add_argument("--orient", choices=["landscape", "portrait"], default="landscape")
    ap.add_argument("--res", choices=["4k", "1080p", "720p"], default=None, help="Override profile resolution")
    ap.add_argument("--fps", type=int, default=None, help="Override profile frame rate (e.g. 60 or 30)")
    ap.add_argument(
        "--pace",
        type=float,
        default=None,
        help="Playback tempo multiplier (default 1.05 documentary pace; e.g. 1.2 brisk or 0.95 relaxed)",
    )
    dr_grp = ap.add_mutually_exclusive_group()
    dr_grp.add_argument("--hdr", dest="hdr", action="store_true", default=None, help="Force HDR10 (Rec.2100 PQ 10-bit)")
    dr_grp.add_argument("--sdr", dest="hdr", action="store_false", help="Force SDR (Rec.709 8-bit)")
    ap.add_argument("--no-characters", action="store_true", help="Hide character portraits and centre the animated diagrams")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Validate local data, bundled fonts, visual assets, and timeline scenes")
    p_chk.add_argument("--strict", action="store_true", help="Exit with code 1 if any asset is missing or invalid")

    p_snap = sub.add_parser("snap", help="Render sample frames and a contact sheet")
    p_snap.add_argument("times", type=float, nargs="+")

    p_cov = sub.add_parser("cover", help="Render a cover image")
    p_cov.add_argument("--out", default=None)

    default_jobs = max(2, min(12, (os.cpu_count() or 8) - 2))
    codec_choices = ["auto", "x265", "x264", "nvenc", "hevc_nvenc", "h264_nvenc"]

    p_ren = sub.add_parser("render", help="Render a time range to dated MP4 (silent by default, or add --audio/--sfx)")
    p_ren.add_argument("a", type=float, nargs="?", default=0.0)
    p_ren.add_argument("b", type=float, nargs="?", default=DURATION)
    p_ren.add_argument("--jobs", type=int, default=default_jobs)
    p_ren.add_argument("--name", default=None, help="Output base name (timestamp `_YYYYMMDD_HHMMSS` is appended automatically)")
    p_ren.add_argument("--date", default=None, help="Override timestamp suffix (default: local YYYYMMDD_HHMMSS)")
    p_ren.add_argument("--no-date", action="store_true", help="Do not append date suffix to output filename")
    p_ren.add_argument("--codec", choices=codec_choices, default="auto")
    p_ren.add_argument("--audio", type=Path, nargs="+", default=None, help="Optional music file(s) or directory to crossfade and mix in")
    p_ren.add_argument("--sfx", action="store_true", help="Synthesize and mix offline procedural documentary SFX")
    p_ren.add_argument("--srt", action="store_true", help="Export synced Chinese SRT subtitles alongside the MP4")
    p_ren.add_argument("--keep-temp", action="store_true", help="Keep intermediate chunk files in output/chunks/")

    p_asm = sub.add_parser("assemble", help="Full pipeline: render complete dated final MP4 with cover & chapters")
    p_asm.add_argument("--jobs", type=int, default=default_jobs)
    p_asm.add_argument("--name", default=None, help="Output base name (timestamp `_YYYYMMDD_HHMMSS` is appended automatically)")
    p_asm.add_argument("--date", default=None, help="Override timestamp suffix (default: local YYYYMMDD_HHMMSS)")
    p_asm.add_argument("--no-date", action="store_true", help="Do not append date suffix to output filename")
    p_asm.add_argument("--codec", choices=codec_choices, default="auto")
    p_asm.add_argument("--audio", type=Path, nargs="+", default=None, help="Optional music file(s) or directory to crossfade and mix in")
    p_asm.add_argument("--sfx", action="store_true", help="Synthesize and mix offline procedural documentary SFX")
    p_asm.add_argument("--srt", action="store_true", help="Export synced Chinese SRT subtitles alongside the MP4")
    p_asm.add_argument("--coldopen", action="store_true", help="Prepend the optional 3s cover intro clip (disabled by default)")
    p_asm.add_argument("--no-coldopen", action="store_true", help=argparse.SUPPRESS)
    p_asm.add_argument("--keep-temp", action="store_true", help="Keep intermediate chunk files in output/chunks/")

    args = ap.parse_args()
    prof = PROFILES[args.profile]
    spec = RenderSpec.from_profile(
        args.profile,
        orient=args.orient,
        res=args.res,
        fps=args.fps,
        hdr=args.hdr,
        show_characters=not args.no_characters,
    )
    audio_bitrate = prof["audio_bitrate"]

    if args.cmd == "check":
        cmd_check(strict=args.strict)
    elif args.cmd == "snap":
        cmd_snap(args.times, spec)
    elif args.cmd == "cover":
        ensure_fonts_loaded()
        if args.out:
            out = Path(args.out)
        else:
            cstem = dated_stem(f"cover_{spec.orient}_{spec.res}")
            out = unique_output_path(OUTPUT_DIR / f"{cstem}.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        render_cover(out, spec)
        print(f"Saved cover: {out}")
    elif args.cmd == "render":
        base_name = args.name or f"{prof['default_name']}_clip"
        stem = dated_stem(base_name, date_tag=args.date, no_date=args.no_date)
        cmd_render(
            args.a,
            args.b,
            args.jobs,
            stem,
            spec,
            args.codec,
            audio=args.audio,
            audio_bitrate=audio_bitrate,
            sfx=args.sfx,
            srt=args.srt,
            keep_temp=args.keep_temp,
        )
    elif args.cmd == "assemble":
        base_name = args.name or prof["default_name"]
        stem = dated_stem(base_name, date_tag=args.date, no_date=args.no_date)
        cmd_assemble(
            stem,
            args.jobs,
            spec,
            args.codec,
            audio=args.audio,
            audio_bitrate=audio_bitrate,
            sfx=args.sfx,
            srt=args.srt,
            cold_open=bool(args.coldopen and not args.no_coldopen),
            keep_temp=args.keep_temp,
        )


if __name__ == "__main__":
    main()
