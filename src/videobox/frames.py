"""Frame sampling helpers: grayscale dumps, signatures, sharpness, motion."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import media


def dump_gray(path: Path, times: list[float], width: int = 160) -> list[np.ndarray]:
    """Extract one downscaled grayscale frame per timestamp."""
    frames: list[np.ndarray] = []
    for t in times:
        proc = media.run(
            [
                media.ffmpeg_bin(), "-v", "error", "-ss", f"{max(t, 0):.3f}",
                "-i", str(path), "-frames:v", "1",
                "-vf", f"scale={width}:-2,format=gray",
                "-f", "rawvideo", "-",
            ],
            capture=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            continue
        buf = np.frombuffer(proc.stdout, dtype=np.uint8)
        if buf.size == 0:
            continue
        height = buf.size // width
        if height < 8:
            continue
        frames.append(buf[: height * width].reshape(height, width).astype(np.float32) / 255.0)
    return frames


def sync_times(duration: float, count: int) -> list[float]:
    if count <= 0 or duration <= 0:
        return []
    step = duration / (count + 1)
    return [step * (i + 1) for i in range(count)]


def signature(frames: list[np.ndarray], grid: int = 8) -> list[float]:
    """Coarse spatial signature of the mid frame, for near-duplicate detection."""
    if not frames:
        return []
    frame = frames[len(frames) // 2]
    h, w = frame.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    out: list[float] = []
    for yi in range(grid):
        for xi in range(grid):
            patch = frame[ys[yi]: ys[yi + 1], xs[xi]: xs[xi + 1]]
            out.append(float(patch.mean()) if patch.size else 0.0)
    return out


def sharpness(frames: list[np.ndarray]) -> float:
    """Mean Laplacian variance over samples (higher = crisper)."""
    if not frames:
        return 0.0
    scores = []
    for frame in frames:
        lap = (
            -4.0 * frame
            + np.roll(frame, 1, 0) + np.roll(frame, -1, 0)
            + np.roll(frame, 1, 1) + np.roll(frame, -1, 1)
        )
        scores.append(float(lap[1:-1, 1:-1].var() * 10000.0))
    return sum(scores) / len(scores)


def brightness(frames: list[np.ndarray]) -> float:
    if not frames:
        return 0.0
    return float(np.mean([f.mean() for f in frames]))


def motion(frames: list[np.ndarray]) -> float:
    """Mean absolute difference between consecutive samples (higher = busier)."""
    if len(frames) < 2:
        return 0.0
    diffs = [
        float(np.abs(frames[i] - frames[i + 1]).mean())
        for i in range(len(frames) - 1)
    ]
    return sum(diffs) / len(diffs)


def temporal_variance(frames: list[np.ndarray]) -> np.ndarray:
    """Per-pixel temporal std across samples."""
    if len(frames) < 2:
        return np.zeros_like(frames[0]) if frames else np.zeros((1, 1), np.float32)
    return np.stack(frames).std(axis=0)
