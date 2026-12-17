"""Scene-boundary cutting into fixed-length candidate clips."""

from __future__ import annotations

import re
from pathlib import Path

from ..media import FFMPEG
import subprocess

SCENE = re.compile(r"pts_time:([0-9.]+)")


def boundaries(path: Path, threshold: float, limit: int = 20000) -> list[float]:
    cmd = [
        FFMPEG, "-hide_banner", "-nostdin", "-i", str(path),
        "-filter:v", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null", "-",
    ]
    try:
        err = subprocess.run(cmd, capture_output=True, text=True, timeout=3600).stderr
    except subprocess.TimeoutExpired:
        return []
    marks = sorted({float(m) for m in SCENE.findall(err)})
    return marks[:limit]


def plan(duration: float, cuts: list[float], length: float, minimum: float, cap: int) -> list[tuple[float, float]]:
    """Split at scene cuts, then chop any long gap into `length` pieces."""
    edges = [0.0] + [c for c in cuts if 0.0 < c < duration] + [duration]
    windows: list[tuple[float, float]] = []
    for start, end in zip(edges, edges[1:]):
        gap = end - start
        if gap < minimum:
            continue
        if gap <= length * 1.5:
            windows.append((round(start, 3), round(end, 3)))
            continue
        cursor = start
        while cursor + minimum <= end:
            stop = min(cursor + length, end)
            windows.append((round(cursor, 3), round(stop, 3)))
            cursor = stop
            if len(windows) >= cap:
                return windows
    return windows[:cap]


def cut(source: Path, out: Path, start: float, end: float) -> Path:
    from ..media import run

    out.parent.mkdir(parents=True, exist_ok=True)
    run([
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(source),
        "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", str(out),
    ])
    return out
