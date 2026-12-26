"""Offline procedural documentary soundscape synthesizer (48 kHz stereo PCM WAV).

Pure NumPy/SciPy synthesis with zero external audio files: subtle harmonic chimes on
breakthroughs, soft low wind bed in AI winters, tension pulse during the ChatGPT pause,
gentle filtered air sweeps on cutscene transitions, catalogue flutter on the October wall,
and a warm closing chord. Designed to stand cleanly alone or sit gently beneath `--audio`.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

from .config import BILIBILI_AUDIO_RATE
from .timeline import BEATS, CLOSING_TS, CUTSCENES, EXCUSE, FADE, INTRO_DUR, OVERVIEW, QUESTION_T, STOP, WALL

SR = int(BILIBILI_AUDIO_RATE)


def _add_stereo(buf: np.ndarray, t0: float, mono: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
    """Mix a mono event into stereo buffer `buf` (N, 2) with equal-power panning (-1..+1)."""
    i0 = int(round(t0 * SR))
    if i0 >= len(buf) or i0 + len(mono) <= 0:
        return
    src0 = max(0, -i0)
    dst0 = max(0, i0)
    n = min(len(mono) - src0, len(buf) - dst0)
    if n <= 0:
        return
    seg = mono[src0 : src0 + n] * gain
    ang = (pan + 1.0) * 0.25 * math.pi
    buf[dst0 : dst0 + n, 0] += seg * math.cos(ang)
    buf[dst0 : dst0 + n, 1] += seg * math.sin(ang)


def _tone(freq: float, dur: float, *, attack: float = 0.015, decay: float = 0.45, harmonics=(1.0, 0.28, 0.08)) -> np.ndarray:
    n = max(1, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros(n, dtype=np.float64)
    for k, amp in enumerate(harmonics, start=1):
        sig += amp * np.sin(2.0 * math.pi * freq * k * t) * np.exp(-t / max(0.03, decay / k))
    att_n = max(1, int(round(attack * SR)))
    env = np.ones(n, dtype=np.float64)
    if att_n < n:
        env[:att_n] = np.sin(np.linspace(0.0, math.pi / 2.0, att_n)) ** 2
    tail = min(n, int(round(0.04 * SR)))
    if tail > 1:
        env[-tail:] *= np.linspace(1.0, 0.0, tail)
    return sig * env


def _chord(freqs: list[float], dur: float, *, attack: float = 0.06, decay: float = 1.8) -> np.ndarray:
    n = max(1, int(round(dur * SR)))
    out = np.zeros(n, dtype=np.float64)
    for f in freqs:
        out += _tone(f, dur, attack=attack, decay=decay, harmonics=(1.0, 0.20, 0.05))
    return out / max(1.0, len(freqs) ** 0.7)


def _filtered_noise(dur: float, lo_hz: float, hi_hz: float, seed: int) -> np.ndarray:
    n = max(64, int(round(dur * SR)))
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n)
    b, a = butter(3, [lo_hz / (SR / 2.0), hi_hz / (SR / 2.0)], btype="band")
    y = filtfilt(b, a, white)
    pk = np.max(np.abs(y)) + 1e-9
    return y / pk


def _whoosh(dur: float, seed: int) -> np.ndarray:
    n = max(64, int(round(dur * SR)))
    t = np.linspace(0.0, 1.0, n)
    env = np.sin(math.pi * t) ** 1.8
    low = _filtered_noise(dur, 180.0, 620.0, seed)
    mid = _filtered_noise(dur, 550.0, 1600.0, seed + 17)
    return (0.65 * low + 0.35 * mid) * env


def synthesize_sfx(
    out_wav: Path,
    duration: float,
    *,
    offset: float = 0.0,
    time_start: float = 0.0,
) -> Path:
    """Synthesize timeline-aligned subtle documentary SFX for `[time_start, time_start + duration]`
    shifted by `offset` (e.g., cold-open length) and save to 48 kHz 16-bit stereo WAV."""
    n_samples = max(1, int(round(duration * SR)))
    buf = np.zeros((n_samples, 2), dtype=np.float64)

    def rel(t_story: float) -> float:
        return (t_story - time_start) + offset

    # Warm pentatonic scale (D major pentatonic across octaves)
    scale = [293.66, 329.63, 369.99, 440.00, 493.88, 587.33, 659.25, 739.99, 880.00]

    # 1. Opening seed shimmer
    _add_stereo(buf, rel(0.15), _chord([293.66, 440.00, 587.33], max(1.8, INTRO_DUR), attack=0.25, decay=1.4), pan=0.0, gain=0.14)

    # 2. Beat arrival pings & major breakthrough swells + winter ambience
    for idx, bt in enumerate(BEATS):
        t_at = rel(bt["at"])
        if bt.get("setback"):
            # Cool low subtle resonant drop + brief wind hush
            _add_stereo(buf, t_at, _tone(146.83, 1.6, attack=0.08, decay=1.0, harmonics=(1.0, 0.15)), pan=-0.15, gain=0.12)
            dur_w = max(1.5, bt["close"] - bt["open"])
            wind = _filtered_noise(dur_w, 95.0, 320.0, 700 + idx)
            env = np.sin(np.linspace(0.0, math.pi, len(wind))) ** 1.3
            _add_stereo(buf, rel(bt["open"]), wind * env, pan=0.0, gain=0.045)
        elif bt.get("major"):
            f = scale[(idx + 2) % len(scale)]
            _add_stereo(buf, t_at, _chord([f, f * 1.5], 1.7, attack=0.02, decay=1.0), pan=0.12 if idx % 2 else -0.12, gain=0.16)
        else:
            f = scale[idx % 6]
            _add_stereo(buf, t_at, _tone(f, 0.55, attack=0.01, decay=0.28, harmonics=(1.0, 0.18)), pan=-0.18 if idx % 2 else 0.18, gain=0.055)

    # 3. Dramatic ChatGPT STOP countdown pulse + resolution chord
    stop_dur = max(0.5, STOP[1] - STOP[0])
    n_pulses = max(3, int(stop_dur / 0.65))
    for k in range(n_pulses):
        tp = rel(STOP[0] + 0.35 + k * (stop_dur - 0.5) / max(1, n_pulses))
        _add_stereo(buf, tp, _tone(110.0, 0.42, attack=0.02, decay=0.26, harmonics=(1.0, 0.25)), pan=0.0, gain=0.12 + 0.02 * k)
    _add_stereo(buf, rel(STOP[1] + 0.05), _chord([293.66, 440.00, 659.25, 880.00], 2.4, attack=0.04, decay=1.6), pan=0.0, gain=0.20)

    # 4. Seven cutscenes: silky intro air sweep + mid-cut wipe whoosh
    for ci, cs in enumerate(CUTSCENES):
        dur_c = cs["t1"] - cs["t0"]
        _add_stereo(buf, rel(cs["t0"]), _whoosh(0.55, 1100 + ci * 31), pan=-0.25, gain=0.085)
        _add_stereo(buf, rel(cs["t0"] + 0.52 * dur_c), _whoosh(0.50, 1400 + ci * 31), pan=0.20, gain=0.10)

    # 5. October 722 manuscript catalogue flutter + reveal pad
    wall_dur = max(0.5, WALL[1] - WALL[0])
    for k in range(16):
        tk = rel(WALL[0] + wall_dur * (k / 16.0))
        _add_stereo(buf, tk, _tone(520.0 + 18.0 * k, 0.14, attack=0.005, decay=0.07, harmonics=(1.0, 0.1)), pan=(k % 5 - 2) * 0.18, gain=0.032)
    _add_stereo(buf, rel(EXCUSE[0]), _chord([220.00, 329.63, 440.00], max(1.6, EXCUSE[1] - EXCUSE[0]), attack=0.12, decay=1.4), pan=0.0, gain=0.14)

    # 6. Overview reveal + closing compression ticks + lingering final question chord
    _add_stereo(buf, rel(OVERVIEW[0]), _whoosh(0.85, 2200), pan=0.0, gain=0.075)
    for k, tc in enumerate(CLOSING_TS):
        f = scale[min(len(scale) - 1, 2 + k)]
        _add_stereo(buf, rel(tc), _tone(f, 0.75, attack=0.015, decay=0.45, harmonics=(1.0, 0.2)), pan=-0.1, gain=0.075)
    _add_stereo(buf, rel(QUESTION_T), _chord([293.66, 369.99, 440.00, 659.25], max(2.8, FADE[1] - QUESTION_T), attack=0.18, decay=2.4), pan=0.0, gain=0.18)

    # Soft saturation & global gentle fade-in/out
    buf = np.tanh(buf * 1.15) * 0.72
    fi = min(n_samples, int(round(0.25 * SR)))
    if fi > 1:
        buf[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    fo = min(n_samples, int(round(2.0 * SR)))
    if fo > 1:
        buf[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    pcm = np.clip(np.round(buf * 32767.0), -32768, 32767).astype(np.int16)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out_wav
