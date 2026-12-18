"""Background-music detection.

A music bed puts energy in the sub/bass band that speech rarely reaches and that stays
steady over time. We measure the low-band to voice-band ratio on a mono segment and
compare it with the temporal stability of that ratio: steady low energy = a bed,
spiky = speech transients.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import media

RATE = 16_000
BAND_LOW = (30, 180)
BAND_VOICE = (300, 3_400)


def _band_energy(spectrum: "np.ndarray", freqs: "np.ndarray", band: tuple[int, int]) -> float:
    mask = (freqs >= band[0]) & (freqs < band[1])
    if not mask.any():
        return 0.0
    return float(spectrum[mask].mean())


def sample_ratio(path: Path, start: float, length: float, window: float = 0.5) -> list[float]:
    """Low/voice energy ratio per window across [start, start+length)."""
    pcm = media.read_pcm(path, start, length, sample_rate=RATE, channels=1)
    if pcm.size < RATE * window:
        return []
    frame = int(RATE * window)
    freqs = np.fft.rfftfreq(frame, 1 / RATE)
    ratios: list[float] = []
    for offset in range(0, pcm.size - frame + 1, frame):
        spectrum = np.abs(np.fft.rfft(pcm[offset:offset + frame] * np.hanning(frame)))
        voice = _band_energy(spectrum, freqs, BAND_VOICE)
        if voice <= 1e-9:
            continue
        ratios.append(_band_energy(spectrum, freqs, BAND_LOW) / voice)
    return ratios


def score(path: Path, start: float, length: float) -> float:
    """0..1 confidence that a music bed is present. Tune with `prep --dry-run`."""
    ratios = sample_ratio(path, start, length)
    if len(ratios) < 2:
        return 0.0
    values = np.asarray(ratios, dtype=float)
    level = float(np.clip(values.mean() / 0.6, 0.0, 1.0))
    stability = 1.0 - float(np.clip(values.std() / (values.mean() + 1e-9), 0.0, 1.0))
    return round(0.6 * level + 0.4 * stability, 3)


def present(confidence: float, gate: float) -> bool:
    return confidence >= gate
