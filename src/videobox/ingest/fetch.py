"""URL-list intake: download playback links with resume, one file per link."""

from __future__ import annotations

from pathlib import Path

from .. import media


def read_list(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"url list not found: {path}")
    urls: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def target(dest_dir: Path, url: str, index: int) -> Path:
    tail = url.split("?")[0].rstrip("/").split("/")[-1] or "stream"
    if "." not in tail:
        tail += ".mp4"
    return dest_dir / f"{index:04d}-{tail}"


def download(url: str, dest: Path, timeout: int = 60) -> Path:
    """Resumable fetch. Partial files stay as .part so a re-run continues."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    media.run(
        [
            media.ffmpeg_bin(),
            "-nostdin", "-y", "-loglevel", "error",
            "-timeout", str(timeout * 1000),
            "-i", url,
            "-c", "copy", "-f", "mp4",
            str(part),
        ],
        timeout=None,
    )
    part.replace(dest)
    return dest


def fetch_all(urls: list[str], dest_dir: Path) -> tuple[list[Path], list[tuple[str, str]]]:
    done: list[Path] = []
    failed: list[tuple[str, str]] = []
    for index, url in enumerate(urls):
        out = target(dest_dir, url, index)
        if out.exists() and out.stat().st_size > 0:
            done.append(out)
            continue
        try:
            done.append(download(url, out))
        except Exception as exc:  # noqa: BLE001 - one bad link must not stop the batch
            failed.append((url, str(exc)))
    return done, failed
