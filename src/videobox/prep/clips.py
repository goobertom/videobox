"""Scene change detection and clip planning."""

from __future__ import annotations

import re
from pathlib import Path

from .. import media

SHOWINFO = re.compile(r"pts_time:([0-9.]+)")


def detect_scenes(path: Path, threshold: float, duration: float, sample_fps: float = 2.0) -> list[float]:
    """Timestamps of visual cuts, capped to the file length. Best effort."""
    if duration <= 0:
        return []
    proc = media.run(
        [
            media.ffmpeg_bin(), "-v", "info", "-i", str(path),
            "-an", "-vf", f"fps={sample_fps},scale=160:-2,select='gt(scene,{threshold})',showinfo",
            "-f", "null", "-",
        ],
        capture=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    stderr = (proc.stderr or b"").decode("utf-8", "replace")
    cuts = sorted({round(float(m), 3) for m in SHOWINFO.findall(stderr)})
    return [t for t in cuts if 0.5 < t < duration - 0.5]


def plan(duration: float, cuts: list[float], clip_seconds: float,
         min_seconds: float, max_seconds: float) -> list[tuple[float, float]]:
    """Split [0, duration) on cuts, cut any over-long run into clip_seconds chunks."""
    bounds = [0.0] + [c for c in cuts if c > 0] + [duration]
    windows: list[tuple[float, float]] = []
    for start, end in zip(bounds, bounds[1:]):
        span = end - start
        while span > max_seconds:
            windows.append((start, start + clip_seconds))
            start += clip_seconds
            span = end - start
        if span >= min_seconds:
            windows.append((start, start + min(span, max_seconds)))
    return [(round(s, 3), round(e, 3)) for s, e in windows]
