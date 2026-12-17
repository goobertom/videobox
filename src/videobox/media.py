"""ffmpeg / ffprobe wrappers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"


class MediaError(RuntimeError):
    pass


def require_tools() -> None:
    for tool in (FFMPEG, FFPROBE):
        if not shutil.which(tool):
            raise MediaError(f"{tool} not on PATH")


def probe(path: Path) -> dict[str, Any] | None:
    """Return normalised stream facts, or None when the file is unusable."""
    cmd = [
        FFPROBE, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return None
    if raw.returncode != 0:
        return None
    try:
        data = json.loads(raw.stdout)
    except json.JSONDecodeError:
        return None

    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        return None
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)

    rate = video.get("avg_frame_rate") or "0/1"
    try:
        num, _, den = rate.partition("/")
        fps = float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    bitrate = data.get("format", {}).get("bit_rate")
    duration = data.get("format", {}).get("duration") or video.get("duration")

    return {
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": round(fps, 3),
        "duration": float(duration or 0),
        "bitrate_kbps": round(float(bitrate) / 1000) if bitrate else 0,
        "vcodec": video.get("codec_name") or "",
        "acodec": (audio or {}).get("codec_name") or "",
        "has_audio": audio is not None,
    }


def run(args: list[str], timeout: int | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise MediaError(result.stderr.strip()[:500] or "ffmpeg failed")
    return result


def rms_db(path: Path) -> float:
    """Mean volume in dBFS via the volumedetect filter."""
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    for line in result.stderr.splitlines():
        if "mean_volume:" in line:
            try:
                return float(line.split("mean_volume:")[1].split("dB")[0])
            except (IndexError, ValueError):
                return -99.0
    return -99.0
