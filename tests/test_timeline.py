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
from ai_history import timeline as tl
from ai_history.assets import OPTIONAL_CHARACTER_SPRITES, audit_assets, ffmpeg_bin, required_all_images
from ai_history.config import CHAR_DIR, DATA_DIR, IMG_DIR, RenderSpec
from ai_history.cutscenes import DIAGRAMS, SCENES
from ai_history.encoding import concat_segments, mux_optional_audio, video_enc_flags
from ai_history.fonts import FONT_FILES, REQUIRED_FONT_FILES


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


if __name__ == "__main__":
    unittest.main()
