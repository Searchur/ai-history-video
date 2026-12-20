"""Verified milestone data loading, dynamic timeline bounds, momentum curve I(t), and math titles."""

from __future__ import annotations

import csv
import datetime
import json
import math
import re
from functools import lru_cache

import numpy as np

from .config import DATA_DIR, smooth

SETBACK_GAIN = 3.0
STORY_START_YEAR = 1943
GPT35_DATE = datetime.date(2022, 11, 30)


def parse_date(d: str) -> datetime.date:
    p = [int(x) for x in d.split("-")]
    if len(p) == 1:
        return datetime.date(p[0], 7, 1)
    if len(p) == 2:
        return datetime.date(p[0], p[1], 15)
    return datetime.date(p[0], p[1], p[2])


def date_to_year(d: str) -> float:
    p = [int(x) for x in d.split("-")]
    if len(p) == 1:
        return p[0] + 0.5
    if len(p) == 2:
        return p[0] + (p[1] - 0.5) / 12
    dt = datetime.date(p[0], p[1], p[2])
    doy = (dt - datetime.date(p[0], 1, 1)).days
    return p[0] + (doy + 0.5) / 365.0


def _detect_story_end_date() -> datetime.date:
    """Derive timeline end date dynamically from the latest milestone in data/milestones.csv."""
    latest = datetime.date(2026, 1, 1)
    path = DATA_DIR / "milestones.csv"
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                dt = parse_date(r["date"])
                if dt > latest:
                    latest = dt
    return latest + datetime.timedelta(days=1)


STORY_END_DATE = _detect_story_end_date()
STORY_END = date_to_year(STORY_END_DATE.isoformat())
GPT35 = date_to_year(GPT35_DATE.isoformat())
DAYS_SINCE_GPT35 = (STORY_END_DATE - GPT35_DATE).days
GRID = np.arange(1940.0, float(STORY_END_DATE.year + 2), 0.005)


def date_label(t: float) -> datetime.date:
    y = int(math.floor(t + 1e-9))
    return datetime.date(y, 1, 1) + datetime.timedelta(days=int((t - y) * 365))


def clock_str(T: float) -> tuple[str, int]:
    y = int(math.floor(T + 1e-6))
    if T < 2023:
        return str(y), 150
    d = datetime.date(y, 1, 1) + datetime.timedelta(days=int((T - y) * 365))
    if T < 2026:
        return f"{y}.{d.month:02d}", 140
    return f"{y}.{d.month:02d}.{d.day:02d}", 112


def countdown_days(T: float) -> int:
    return max(0, (GPT35_DATE - date_label(T)).days)


def winter_amount(t: float) -> float:
    v = 0.0
    for a, b in ((1974.0, 1980.0), (1987.0, 1993.0)):
        v = max(v, float(smooth((t - a) / 1.2) * (1 - smooth((t - b) / 1.5))))
    return v


@lru_cache(None)
def math_titles() -> tuple[list[tuple[str, str]], set[int]]:
    """Result-family titles for the closing manuscript wall."""
    with open(DATA_DIR / "openai_math_families.json", encoding="utf-8") as fh:
        d = json.load(fh)
    fams = [tuple(f) for f in d["families"]]
    famous = {
        i
        for i, (_, tt) in enumerate(fams)
        if re.search(
            r"Riemann|Hilbert|BSD|Birch|Navier|Kakeya|Hodge|Langlands|Goldbach|"
            r"Erdős|Ramsey|De Giorgi|Catalan|Exponential Time|Yang–Mills|Valiant|abc conjecture|Beal|Schanuel",
            tt,
        )
    }
    return fams, famous


@lru_cache(None)
def build_curve(beats_tuple: tuple, flash_tuple: tuple) -> dict:
    """Compute the momentum curve I(t) from verified milestones, main nodes, and side flashes."""
    rows = []
    with open(DATA_DIR / "milestones.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                dict(
                    t=date_to_year(r["date"]),
                    w=float(r["weight"]),
                    label=r["cn_label"],
                    tier=r["tier"],
                    original=r["original"],
                    span=float(r["span_years"] or 0),
                    date=r["date"],
                )
            )
    idx = np.zeros_like(GRID)
    for r in rows:
        t, w = r["t"], r["w"]
        if w < 0:
            a, b, w = t, t + min(r["span"] or 3.0, 6.0), w * SETBACK_GAIN
        else:
            w *= 1 + 1.5 * float(smooth((t - 2022.9) / 0.6))
            tau = 3.2 if t < 1990 else 1.8 if t < 2005 else 1.0 if t < 2016 else 0.6 if t < 2024 else 0.35
            a, b = t - tau, t
        idx += w * smooth((GRID - a) / (b - a))
    for year, major, lift in beats_tuple:
        if major or lift:
            idx += (major + lift) * smooth((GRID - (year - 0.12)) / 0.12)
    for d_, tag_ in flash_tuple:
        y_ = date_to_year(d_)
        if y_ > 2022.95 and tag_ != "新闻":
            idx += 22 * smooth((GRID - (y_ - 0.02)) / 0.02)
    idx = np.maximum(idx, 0.0) * smooth((GRID - 1943.0) / 2.0)
    return dict(rows=rows, idx=idx, run_max=np.maximum.accumulate(idx))
