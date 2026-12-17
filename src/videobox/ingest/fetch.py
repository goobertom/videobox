"""URL-list fetching (m3u8 / mp4)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .. import dedupe


def read_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"url list not found: {path}")
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def fetch(url: str, dest_dir: Path, retries: int = 3, cookies: str = "", ua: str = "") -> Path | None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{dedupe.hash_text(url)}.mp4"
    if target.exists() and target.stat().st_size > 0:
        return target

    partial = target.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
    if cookies:
        cmd += ["-cookies", cookies]
    if ua:
        cmd += ["-user_agent", ua]
    cmd += ["-i", url, "-c", "copy", str(partial)]

    for attempt in range(1, retries + 1):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and partial.exists() and partial.stat().st_size > 0:
            shutil.move(partial, target)
            return target
        if attempt == retries:
            partial.unlink(missing_ok=True)
            return None
    return None
