"""Audio handling for clips.

Music-free clips are the only usable voice-clone material, so the audio track
is kept or dropped per clip according to ``prep.music.mode``.
"""

from __future__ import annotations

from pathlib import Path

from ..media import run


def mode(cfg, music: bool) -> str:
    configured = str((cfg.get("prep") or {}).get("music", {}).get("mode") or "flag")
    if not music:
        return "keep"
    return configured if configured in {"keep", "flag", "mute", "reject"} else "flag"


def extract(source: Path, dest: Path, start: float, end: float, sample_rate: int) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    run([
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(source),
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dest),
    ])
    return dest


def strip(cfg) -> bool:
    """Should the clip itself keep its audio track?"""
    audio = (cfg.get("prep") or {}).get("audio") or {}
    return bool(audio.get("enabled", True))


def voice_eligible(cfg, music: bool, has_chat: bool, duration: float) -> bool:
    configured = str((cfg.get("prep") or {}).get("music", {}).get("mode") or "flag")
    if not strip(cfg):
        return False
    if music and configured in {"mute", "reject"}:
        return False
    if has_chat:
        return False
    return duration >= float((cfg.get("voice") or {}).get("min_clip_seconds") or 4.0)
