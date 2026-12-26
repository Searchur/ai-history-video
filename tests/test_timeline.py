"""Run with python -m unittest discover -s tests from the project environment."""

import csv
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np

from ai_history import data_loader as dates
from ai_history import renderer as rn
from ai_history import timeline as tl
from ai_history.assets import OPTIONAL_CHARACTER_SPRITES, audit_assets, ffmpeg_bin, required_all_images
from ai_history.config import CHAR_DIR, DATA_DIR, IMG_DIR, SERIF, RenderSpec
from ai_history.cutscenes import DIAGRAMS, SCENES
from ai_history.encoding import (
    concat_segments,
    mux_optional_audio,
    video_enc_flags,
    write_chapters_artifacts,
    write_srt_subtitles,
)
from ai_history.fonts import FONT_FILES, REQUIRED_FONT_FILES, ensure_fonts_loaded, measure_advance
from ai_history.sfx import synthesize_sfx


class CalendarTests(unittest.TestCase):
    def test_calendar_round_trip(self):
        # Every day across a leap year, including both transitions across December 31.
        day = date(2023, 12, 31)
        while day <= date(2025, 1, 1):
            year = dates.date_to_year(day.isoformat())
            self.assertEqual(dates.date_label(year), day)
            self.assertEqual(dates.clock_str(year)[0], day.strftime("%Y.%m"))
            day += timedelta(days=1)

    def test_countdown_and_last_milestone(self):
        self.assertEqual(dates.CHATGPT_DATE, date(2022, 11, 30))
        self.assertEqual(dates.date_label(dates.CHATGPT), dates.CHATGPT_DATE)
        self.assertEqual(dates.countdown_days(dates.date_to_year("2022-11-29")), 1)
        self.assertEqual(dates.countdown_days(dates.CHATGPT), 0)
        last = max(dates.parse_date(row["date"]) for row in tl.data()["rows"])
        self.assertEqual(dates.STORY_END_DATE, last)
        self.assertEqual(dates.date_label(tl.story(tl.DURATION)), last)
        self.assertEqual(dates.DAYS_SINCE_CHATGPT, (last - dates.CHATGPT_DATE).days)
        self.assertEqual(dates.clock_str(dates.STORY_END)[0], last.strftime("%Y.%m.%d"))

    def test_overview_dates_match_their_coordinates(self):
        for year, label, title in tl.LANDMARKS:
            with self.subTest(title=title):
                day = dates.date_label(year)
                self.assertIn(label, {day.strftime(fmt) for fmt in ("%Y", "%Y.%m", "%m.%d", "%Y.%m.%d")})

    def test_single_date_titles_agree_with_the_clock(self):
        for beat in tl.BEATS:
            # A date range or an era label need not refer to a single day.
            stamp = re.search(r"·\s*((?:19|20)\d{2}(?:\.\d{2}){0,2})$", beat["title"])
            if stamp:
                with self.subTest(title=beat["title"]):
                    day = dates.date_label(tl.story(beat["at"]))
                    self.assertTrue(day.strftime("%Y.%m.%d").startswith(stamp.group(1)), day)


class ContentTests(unittest.TestCase):
    def test_sources_dates_and_dependencies(self):
        with (DATA_DIR / "milestones.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        events = {(r["date"], r["original"]) for r in rows}
        self.assertEqual(len(events), len(rows))
        days = [dates.parse_date(r["date"]) for r in rows]
        self.assertEqual(days, sorted(days))
        for row in rows:
            self.assertNotIn(None, row)
            self.assertTrue(row["source_url"].startswith(("https://", "http://")), row)
        with (DATA_DIR / "builds_on.csv").open(encoding="utf-8", newline="") as f:
            for edge in csv.DictReader(f):
                self.assertNotIn(None, edge)
                self.assertIn((edge["node_date"], edge["node_original"]), events)
                self.assertLessEqual(dates.parse_date(edge["pred_date"]), dates.parse_date(edge["node_date"]))
                if edge["pred_in_table"] == "yes":
                    self.assertIn((edge["pred_date"], edge["pred_original"]), events)
        for beat in tl.BEATS:
            self.assertIn(beat["date"], {d for d, _ in events}, beat["title"])
            for when, title in beat.get("echo", ()):
                self.assertLess(when, beat["year"], title)

    def test_archive_captions_and_interludes(self):
        inventory = {p.relative_to(IMG_DIR).as_posix() for p in IMG_DIR.rglob("*")
                     if p.suffix.lower() in {".jpg", ".png"}}
        self.assertEqual(inventory, set(required_all_images()))
        for b in tl.BEATS:
            self.assertTrue(b.get("readout") or b.get("image") or b.get("viz"), b["label"])
            if b.get("image"):
                self.assertTrue(b.get("photo_caption"), b["label"])
        self.assertEqual({cs["kind"] for cs in tl.CUTSCENES}, set(SCENES))
        self.assertEqual(set(SCENES), set(DIAGRAMS))
        for cs in tl.CUTSCENES:
            self.assertTrue(any(b["year"] == cs["date"] and b["close"] == cs["t0"] for b in tl.BEATS))
        char_inventory = {
            p.relative_to(CHAR_DIR).as_posix()
            for p in CHAR_DIR.rglob("*")
            if p.suffix.lower() in {".jpg", ".png"}
        }
        self.assertEqual(char_inventory, set(OPTIONAL_CHARACTER_SPRITES))
        for kind, (_, profile, front, *_) in SCENES.items():
            for pose in (profile, front):
                with self.subTest(kind=kind, pose=pose):
                    self.assertIn(f"{pose}.png", char_inventory)
        audit = audit_assets()
        self.assertEqual(audit["char_present"], audit["char_total"])
        self.assertFalse(audit["char_issues"])

    def test_october_catalogue_is_the_dated_revision(self):
        families, _ = dates.math_titles()
        self.assertEqual([int(num) for num, _ in families],
                         [i for i in range(1, 378) if i not in {45, 61, 70, 123, 163}])

    def test_archive_versions_on_screen(self):
        cards = {b["date"]: b for b in tl.BEATS}
        for date, filename, year in [
            ("1956-06-18", "dartmouth_p1.png", "1955"),
            ("1958-07", "mark1_perceptron_fig2.png", "1960"),
            ("2018-10-11", "bert_p1.png", "2019"),
            ("2025-08-05", "world_models_p1.png", "2018"),
            ("2026-01-29", "metr_fig1.png", "2025"),
        ]:
            self.assertEqual(cards[date]["image"], filename)
            self.assertIn(year, cards[date]["photo_caption"])


class TimelineTests(unittest.TestCase):
    def test_dense_feeds_are_readable_outside_interludes(self):
        holds = [tl.STOP, tl.WALL, tl.EXCUSE, *[(cs["t0"], cs["t1"]) for cs in tl.CUTSCENES]]
        days = [dates.parse_date(d) for d, *_ in tl.FLASH]
        self.assertEqual(days, sorted(days))
        for event in tl.flashes():
            start = event["t"]
            with self.subTest(name=event["name"]):
                self.assertFalse(any(start < b and start + 2 > a for a, b in holds))
                for dt in (.28, 1.0, 1.95):
                    layout = tl.flash_layout(start+dt, 0, 0, 675)
                    self.assertIn(event, [f for f, _, a, _ in layout if a > .90])
                    self.assertTrue(all(y+40 <= 1080 for _, y, _, _ in layout))


    def test_clock_never_reverses_or_overshoots(self):
        spec = RenderSpec.from_profile("test")
        frames = np.arange(round(tl.DURATION * spec.fps)) / spec.fps
        years = tl.story_vec(frames)
        self.assertEqual(years[0], dates.STORY_START_YEAR)
        self.assertTrue(np.all(np.diff(years) >= -1e-10))
        self.assertEqual(years[-1], dates.STORY_END)

    def test_main_cards_hit_their_dates_in_order(self):
        previous_close = 0
        for beat in tl.BEATS:
            with self.subTest(title=beat["title"]):
                self.assertLessEqual(previous_close, beat["open"])
                self.assertLess(beat["open"], beat["at"])
                self.assertLess(beat["at"], beat["close"])
                self.assertLessEqual(beat["close"], tl.OVERVIEW[0])
                # Protect against a card disappearing immediately behind a cutscene.
                self.assertGreaterEqual(beat["close"] - beat["open"], 1.5)
                self.assertAlmostEqual(tl.story(beat["at"]), beat["year"], places=7)
            previous_close = beat["close"]

    def test_transitions_and_cutscene_holds(self):
        cuts = [(scene["t0"], scene["t1"]) for scene in tl.CUTSCENES]
        intervals = sorted([tl.STOP, *cuts, tl.WALL, tl.EXCUSE, tl.OVERVIEW, tl.FADE])
        for start, end in intervals:
            self.assertTrue(0 <= start < end <= tl.DURATION + 0.005)
        for (_, end), (start, _) in pairwise(intervals):
            self.assertLessEqual(end, start)
        for scene in tl.CUTSCENES:
            with self.subTest(kind=scene["kind"]):
                start, end = scene["t0"], scene["t1"]
                self.assertLessEqual(end, tl.OVERVIEW[0])
                self.assertAlmostEqual(tl.story(start), scene["date"])
                self.assertAlmostEqual(tl.story(start), tl.story(end))
                self.assertFalse(any(start <= beat["at"] < end for beat in tl.BEATS))
        self.assertEqual(len(tl.CLOSING_TS), len(tl.CLOSING))
        times = [tl.OVERVIEW[1], *tl.CLOSING_TS, tl.QUESTION_T, tl.FADE[0]]
        self.assertTrue(all(a < b for a, b in pairwise(times)))

    def test_flash_feed_has_every_event_once_and_newest_first(self):
        expected = Counter((name, dates.date_to_year(stamp)) for stamp, name, _, _ in tl.FLASH)
        events = tl.flashes()
        self.assertEqual(Counter((f["name"], f["year"]) for f in events), expected)
        for event in events:
            with self.subTest(name=event["name"]):
                t = event["t"] + 0.25
                self.assertTrue(0 <= event["t"] < tl.OVERVIEW[0])
                self.assertGreaterEqual(tl.story(t), event["year"])
                visible = [f for f, _, alpha, _ in tl.flash_layout(t, 0, 0) if alpha > 0]
                self.assertIn(event, visible)
                self.assertTrue(all(a["t"] >= b["t"] for a, b in pairwise(visible)))

    def test_offline_manifest(self):
        audit = audit_assets()
        self.assertTrue(audit["ok"], audit)
        self.assertEqual(audit["images_total"], len(set(required_all_images())))
        self.assertEqual(set(REQUIRED_FONT_FILES), {name for name, _ in FONT_FILES.values()})
        self.assertEqual(audit["fonts_total"], len(REQUIRED_FONT_FILES))


@unittest.skipUnless(shutil.which("ffprobe"), "ffprobe is required to inspect stream timestamps")
class EncodingTests(unittest.TestCase):
    def test_cfr_and_audio_end_on_the_same_frame(self):
        spec = RenderSpec.from_profile("test")
        self.assertEqual((spec.w, spec.h, spec.fps, spec.hdr), (1280, 720, 30, False))
        # 31 frames per chunk forces a fractional millisecond at each seam.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chunk = folder / "part.mp4"
            music = folder / "tone.wav"
            video = folder / "joined.mp4"
            final = folder / "mix.mp4"
            ffmpeg = [ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i"]
            subprocess.run([*ffmpeg, "testsrc2=s=160x90:r=30", "-frames:v", "31",
                            *video_enc_flags("auto", spec), str(chunk)], check=True)
            subprocess.run([*ffmpeg, "sine=duration=0.3:sample_rate=44100", str(music)], check=True)
            frames = 31 * 4
            duration = concat_segments([(chunk, 31)] * 4, video, folder / "list.txt", "auto", spec)
            self.assertEqual(duration, frames / spec.fps)
            mux_optional_audio(video, final, duration, music, "auto", spec)
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-show_packets", "-of", "json", str(final)
            ]))
            v, a = probe["streams"]
            self.assertEqual((v["r_frame_rate"], v["avg_frame_rate"]), ("30/1", "30/1"))
            self.assertEqual(v["time_base"], "1/30000")
            packets = [p for p in probe["packets"] if p["codec_type"] == "video"]
            self.assertEqual(sorted(p["pts"] for p in packets), list(range(0, frames * 1000, 1000)))
            self.assertTrue(all(b["dts"] - a["dts"] == 1000 for a, b in pairwise(packets)))
            self.assertTrue(all(p["duration"] == 1000 for p in packets))
            self.assertEqual((a["start_pts"], a["time_base"], a["duration_ts"]), (0, "1/48000", frames * 1600))

    def test_sfx_and_native_mp4_chapters_and_srt(self):
        spec = RenderSpec.from_profile("test")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            chunk = folder / "part.mp4"
            final = folder / "with_sfx_chapters.mp4"
            sfx_wav = folder / "sfx.wav"
            ffmeta = folder / "chapters.ffmeta"
            chap_txt = folder / "chapters.txt"
            srt_path = folder / "subs.srt"
            ffmpeg = [ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i"]
            subprocess.run([*ffmpeg, "testsrc2=s=160x90:r=30", "-frames:v", "60",
                            *video_enc_flags("auto", spec), str(chunk)], check=True)
            synthesize_sfx(sfx_wav, 2.0, offset=0.0, time_start=0.0)
            write_chapters_artifacts(tl.DURATION, ffmeta, chap_txt, offset=0.0)
            write_srt_subtitles(srt_path, offset=0.0)
            self.assertIn("00:00", chap_txt.read_text(encoding="utf-8"))
            self.assertIn("00:00:00,100 -->", srt_path.read_text(encoding="utf-8"))
            mux_optional_audio(chunk, final, 2.0, None, "auto", spec, sfx_wav=sfx_wav, chapters_meta=ffmeta)
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", str(final)
            ]))
            av_types = [s["codec_type"] for s in probe["streams"] if s["codec_type"] in ("video", "audio")]
            self.assertEqual(av_types, ["video", "audio"])
            self.assertGreaterEqual(len(probe["chapters"]), 15)


class LayoutAndTypographyTests(unittest.TestCase):
    def test_no_broken_ellipsis_or_tiny_orphan_wraps(self):
        for bt in tl.BEATS:
            for key, count in (("desc", 14), ("first", 16), ("story", 17), ("fore", 18)):
                txt = bt.get(key)
                if not txt:
                    continue
                for para in txt.splitlines():
                    lines = rn.wrap(para, count)
                    for idx, ln in enumerate(lines):
                        with self.subTest(date=bt["date"], key=key, line=ln):
                            # Never split ellipsis or em-dash across lines
                            self.assertFalse(ln.endswith("…") and not ln.endswith("……"))
                            self.assertFalse(ln.startswith("…") and not ln.startswith("……"))
                            if idx > 0:
                                self.assertNotIn(ln[0], "，。、；：」）！？》】”")
                            if idx < len(lines) - 1:
                                self.assertNotIn(ln[-1], "「『（《【“")
                    if len(lines) > 1:
                        self.assertGreaterEqual(len(lines[-1].strip()), 3, (bt["date"], key, lines))

    def test_no_active_vs_keep_label_overlap(self):
        import cairo

        ensure_fonts_loaded()
        spec = RenderSpec(orient="landscape", res="1080p", fps=30, hdr=False)
        tmp = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
        ctx = cairo.Context(tmp)
        for bt in tl.BEATS:
            t = (bt["at"] + bt["close"]) / 2
            T = tl.story(t)
            cam = rn.camera(T, 0.0, spec)
            ts = rn.sample_ts(cam, 1943.0, 420)
            xs, ys = rn.sx(cam, ts), rn.line_y(cam, ts)
            x, y = float(rn.sx(cam, min(bt["year"], T))), float(rn.line_y(cam, min(bt["year"], T)))
            lw = measure_advance(ctx, bt["label"], SERIF, 30, bold=False)
            cx_l = max(cam["x_left"] + lw * 0.5 + 8, min(x, 1394 - lw * 0.5))
            nearby = ys[(xs >= cx_l - lw * 0.5 - 6) & (xs <= cx_l + lw * 0.5 + 6)]
            baseline = max(y, float(nearby.max()) if nearby.size else y) + 50
            ab = (cx_l - lw * 0.5, baseline - 28.0, cx_l + lw * 0.5, baseline + 6.0)
            hxp = float(xs[-1])
            for _prio, _idx, ty, name, bt_close in rn._keep_items():
                if ty > T - 0.02:
                    continue
                if bt_close is not None and t < bt_close + 0.15:
                    continue
                kx, ky = float(rn.sx(cam, ty)), float(rn.line_y(cam, ty))
                if kx < cam["x_left"] + 24 or hxp - kx < 36:
                    continue
                kw = measure_advance(ctx, name, SERIF, 24, bold=False)
                kb = (kx + 10.0, ky + 12.0, kx + 10.0 + kw, ky + 40.0)
                clr = rn._box_clear_factor(kb, ab, pad_x=14.0, fade_x=34.0, pad_y=8.0, fade_y=18.0)
                ox = min(ab[2], kb[2]) - max(ab[0], kb[0])
                oy = min(ab[3], kb[3]) - max(ab[1], kb[1])
                if ox > 0 and oy > 0:
                    self.assertLessEqual(clr, 0.05, (bt["date"], bt["label"], name, clr))

    def test_overview_leader_lines_clear_of_text(self):
        ensure_fonts_loaded()
        orient = "landscape"
        spec = RenderSpec(orient=orient, res="1080p", fps=30, hdr=False)
        cam_f = rn.camera(dates.STORY_END, 1.0, spec)
        plan = rn._overview_landmark_layout(orient)
        up_items = []
        for (ty, dl, name), (kind, dx, dy, wn, wd) in zip(tl.LANDMARKS, plan):
            if kind != "up":
                continue
            x, y = float(rn.sx(cam_f, ty)), float(rn.line_y(cam_f, ty))
            lx, ly = x + dx, y + dy
            w_ = max(wn, wd) + 8.0
            bx = (lx - w_ / 2, ly - 46.0, lx + w_ / 2, ly + 6.0)
            seg = ((x, y - 6.0), (lx, ly + 8.0))
            up_items.append((name, bx, seg))
        closing_box = (340.0, 0.0, 1110.0, 476.0)
        for i, (n1, b1, s1) in enumerate(up_items):
            with self.subTest(orient=orient, label_vs_closing=n1):
                ox = min(b1[2], closing_box[2]) - max(b1[0], closing_box[0])
                oy = min(b1[3], closing_box[3]) - max(b1[1], closing_box[1])
                self.assertFalse(ox > 0 and oy > 0)
            for j, (n2, b2, _s2) in enumerate(up_items):
                if i == j:
                    continue
                with self.subTest(orient=orient, leader=n1, text=n2):
                    self.assertFalse(rn._seg_hits_box(s1[0], s1[1], b2, margin=2.0))


if __name__ == "__main__":
    unittest.main()
