"""Captions: deterministic template first, optional local VLM second."""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

SHOTS = ("wide shot", "medium shot", "close-up", "three-quarter view")
MOTIONS = ("steady", "slowly panning", "handheld")

TEMPLATE = "a webcam model, {model}, {shot}, {motion} camera, indoor room lighting"


def template_caption(record: dict, configured: str, index: int) -> str:
    shot = SHOTS[index % len(SHOTS)]
    motion = MOTIONS[(index // len(SHOTS)) % len(MOTIONS)]
    text = configured or TEMPLATE
    return text.format(model=(record.get("model") or "unknown").replace("-", " "), shot=shot, motion=motion)


def vlm_caption(command: str, clip: Path, fallback: str) -> str:
    if not command:
        return fallback
    try:
        result = subprocess.run(
            shlex.split(command.format(clip=str(clip))),
            capture_output=True, text=True, timeout=600,
        )
    except (subprocess.SubprocessError, ValueError):
        return fallback
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if result.returncode == 0 and lines else fallback


def prefix(record: dict, base: str, with_chat: bool) -> str:
    """Mark supplements and chat-burned clips so they are not confused with the rest."""
    tags = []
    if record.get("source_kind") == "supplement":
        tags.append("same performer, different recording")
    if with_chat:
        tags.append("chat overlay visible")
    return f"{base}, {', '.join(tags)}" if tags else base
