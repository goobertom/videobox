"""Frame sampling for metrics: blur, motion, signatures, chat bands."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np

from .media import FFMPEG

SIZE = 64


def sample(path: Path, count: int = 8, width: int = SIZE, height: int = SIZE) -> np.ndarray:
    """Grayscale frames as float32 in [0,1], shape (n, h, w). Empty on failure."""
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-i", str(path),
        "-vf", f"fps=1/2,scale={width}:{height},format=gray",
        "-frames:v", str(count),
        "-f", "rawvideo", "-",
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=180).stdout
    except subprocess.TimeoutExpired:
        return np.empty((0, height, width), dtype=np.float32)
    frame_bytes = width * height
    usable = len(raw) - (len(raw) % frame_bytes)
    if not usable:
        return np.empty((0, height, width), dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype=np.uint8).reshape(-1, height, width).astype(np.float32) / 255.0


def blur_score(frames: np.ndarray) -> float:
    """Mean absolute Laplacian (x1000): low means soft or upscaled."""
    if frames.size == 0:
        return 0.0
    scores = []
    for frame in frames:
        lap = (
            -4.0 * frame
            + np.roll(frame, 1, 0) + np.roll(frame, -1, 0)
            + np.roll(frame, 1, 1) + np.roll(frame, -1, 1)
        )
        scores.append(float(np.abs(lap[1:-1, 1:-1]).mean()))
    return round(float(np.mean(scores)) * 1000, 2)


def motion_score(frames: np.ndarray) -> float:
    """Mean frame-to-frame delta: near 0 is a frozen picture."""
    if len(frames) < 2:
        return 0.0
    deltas = [float(np.abs(frames[i] - frames[i + 1]).mean()) for i in range(len(frames) - 1)]
    return round(float(np.mean(deltas)), 4)


def signature(frames: np.ndarray) -> list[float]:
    """Coarse 8x8 brightness signature for near-duplicate rejection."""
    if frames.size == 0:
        return []
    pooled = frames.mean(axis=0)
    step = max(1, pooled.shape[0] // 8)
    grid = pooled[::step, ::step][:8, :8]
    return [round(float(value), 4) for value in grid.flatten()]


def row_profile(frames: np.ndarray) -> list[float]:
    """Per-row temporal variance: the chat band flickers, the scene does not."""
    if frames.size == 0:
        return []
    return [round(float(v), 6) for v in frames.var(axis=(0, 2))]


def entropy(frames: np.ndarray) -> float:
    if frames.size == 0:
        return 0.0
    hist = np.histogram(frames, bins=32, range=(0.0, 1.0))[0].astype(np.float64)
    probs = hist / max(hist.sum(), 1)
    probs = probs[probs > 0]
    return round(float(-(probs * np.log2(probs)).sum()), 4)


def finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)
