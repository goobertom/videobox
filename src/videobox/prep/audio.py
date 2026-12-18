"""Audio handling: per-clip wavs for lipsync and long-form voice slices."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import media


def segment_sample_rate() -> int:
    return 16_000


def extract_wav(src: Path, dest: Path, start: float, length: float, rate: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    media.run(
        [
            media.ffmpeg_bin(), "-v", "error", "-y",
            "-ss", f"{max(start, 0):.3f}", "-t", f"{max(length, 0):.3f}", "-i", str(src),
            "-vn", "-ac", "1", "-ar", str(rate or segment_sample_rate()),
            "-c:a", "pcm_s16le", str(dest),
        ]
    )


def rms(wav: Path) -> float:
    """Mean RMS of a mono 16-bit wav, for silence rejection."""
    proc = media.run(
        [
            media.ffmpeg_bin(), "-v", "error", "-i", str(wav),
            "-ac", "1", "-ar", "16000", "-f", "s16le", "-",
        ],
        capture=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return 0.0
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples ** 2)))


def slice_for_voice(src: Path, out_dir: Path, min_s: float, max_s: float, min_rms: float) -> int:
    """Chop a track into speech-length slices, dropping near-silence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = media.duration_s(media.probe(src))
    if duration <= 0:
        return 0
    kept = 0
    start = 0.0
    while start < duration - min_s:
        length = min(max_s, duration - start)
        dest = out_dir / f"{src.stem}_{int(start * 1000):08d}.wav"
        if not dest.exists():
            extract_wav(src, dest, start, length)
        if dest.exists() and rms(dest) >= min_rms:
            kept += 1
        else:
            dest.unlink(missing_ok=True)
        start += length
    return kept
