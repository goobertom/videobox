"""Background-music detection.

Heuristic, not a classifier: music has sustained harmonic peaks, a steady
energy envelope and little silence; speech is bursty with near-silent gaps.
Scores are advisory — ``prep.music.mode`` decides what happens (flag/mute/reject).
The score is also the gate for the voice clone, which must not train on music.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import numpy as np

from .media import FFMPEG, MediaError

SAMPLE_RATE = 16000
SECONDS = 20


def _pcm(path: Path) -> np.ndarray:
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path), "-t", str(SECONDS), "-ac", "1",
        "-ar", str(SAMPLE_RATE), "-f", "f32le", "-",
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=180).stdout
    except subprocess.TimeoutExpired:
        return np.empty(0, dtype=np.float32)
    usable = len(raw) - (len(raw) % 4)
    return np.frombuffer(raw[:usable], dtype=np.float32)


def analyse(path: Path) -> tuple[bool, float]:
    """(music_present, score 0..1)."""
    pcm = _pcm(path)
    if pcm.size < SAMPLE_RATE:
        return False, 0.0

    window = 1024
    hop = 512
    frames = 1 + (pcm.size - window) // hop
    if frames < 8:
        return False, 0.0

    shape = (frames, window)
    strides = (hop * pcm.strides[0], pcm.strides[0])
    chunks = np.lib.stride_tricks.as_strided(pcm, shape=shape, strides=strides)

    rms = np.sqrt((chunks ** 2).mean(axis=1)) + 1e-9
    envelope = rms / rms.max()

    # speech leaves gaps; music holds a floor
    silent_ratio = float((envelope < 0.08).mean())
    floor = float(np.median(envelope))

    # tonal concentration: how much energy sits in the strongest few bins
    spectra = np.abs(np.fft.rfft(chunks * np.hanning(window), axis=1))
    spectra /= spectra.sum(axis=1, keepdims=True) + 1e-9
    top = np.sort(spectra, axis=1)[:, -6:].sum(axis=1)
    tonal = float(np.median(top))

    # speech keeps its energy low and centred; music spreads into the highs
    bands = np.array_split(spectra.mean(axis=0), 8)
    high_share = float(sum(b.sum() for b in bands[5:]))

    score = 0.0
    score += 0.40 * (1.0 - min(1.0, silent_ratio / 0.25))
    score += 0.25 * min(1.0, floor / 0.35)
    score += 0.20 * min(1.0, tonal / 0.55)
    score += 0.15 * min(1.0, high_share / 0.22)
    return score >= 0.62, round(min(1.0, score), 3)


def external(command: str, path: Path) -> tuple[bool, float]:
    """Run a user classifier; it must print a single 0..1 score."""
    try:
        out = subprocess.run(
            shlex.split(command.format(audio=str(path))),
            capture_output=True, text=True, timeout=300,
        )
        score = float(out.stdout.strip().split()[0])
    except (subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise MediaError(f"music classifier failed: {exc}") from exc
    return score >= 0.5, round(score, 3)
