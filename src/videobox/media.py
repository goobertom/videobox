"""ffmpeg/ffprobe discovery and process helpers shared by every stage."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

ENV_FFMPEG = "VIDEOBOX_FFMPEG_BIN"
ENV_FFPROBE = "VIDEOBOX_FFPROBE_BIN"


class ToolError(RuntimeError):
    pass


def ffmpeg_bin() -> str:
    exe = os.environ.get(ENV_FFMPEG) or "ffmpeg"
    found = shutil.which(exe) or (exe if Path(exe).is_file() else None)
    if not found:
        raise ToolError(f"ffmpeg not found (set {ENV_FFMPEG})")
    return found


def ffprobe_bin() -> str:
    exe = os.environ.get(ENV_FFPROBE) or "ffprobe"
    found = shutil.which(exe) or (exe if Path(exe).is_file() else None)
    if not found:
        raise ToolError(f"ffprobe not found (set {ENV_FFPROBE})")
    return found


def run(cmd: Sequence[str], *, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and proc.returncode != 0:
        tail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-8:]
        raise ToolError(f"{Path(cmd[0]).name} exited {proc.returncode}: " + " | ".join(tail))
    return proc


def probe(path: Path) -> dict[str, Any]:
    """Return a normalised ffprobe result. Raises ToolError on unreadable input."""
    proc = run(
        [
            ffprobe_bin(), "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ],
        capture=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ToolError(f"unreadable media: {path}")
    data: dict[str, Any] = json.loads(proc.stdout or b"{}")
    if not data.get("streams"):
        raise ToolError(f"no streams: {path}")
    return data


def video_stream(info: dict[str, Any]) -> dict[str, Any] | None:
    for s in info.get("streams", []):
        if s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1:
            return s
    return None


def audio_stream(info: dict[str, Any]) -> dict[str, Any] | None:
    for s in info.get("streams", []):
        if s.get("codec_type") == "audio":
            return s
    return None


def duration_s(info: dict[str, Any]) -> float:
    for raw in (info.get("format", {}).get("duration"),):
        try:
            if raw is not None:
                return float(raw)
        except (TypeError, ValueError):
            pass
    return 0.0


def frame_size(info: dict[str, Any]) -> tuple[int, int]:
    vs = video_stream(info) or {}
    return int(vs.get("width") or 0), int(vs.get("height") or 0)


def fps(info: dict[str, Any]) -> float:
    vs = video_stream(info) or {}
    num, _, den = str(vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "0/1").partition("/")
    try:
        value = float(num) / float(den or 1)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0
    return value if value > 0 else 0.0


def bitrate_kbps(info: dict[str, Any]) -> float:
    try:
        return float(info.get("format", {}).get("bit_rate") or 0) / 1000.0
    except (TypeError, ValueError):
        return 0.0
