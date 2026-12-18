"""Ingest: discover sources, hash, probe, gate, normalise, extract audio."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Iterable

from .. import chat, dedupe, media
from ..config import Config
from ..manifest import KIND_NORMALIZED, KIND_REJECT, KIND_SOURCE, STAGE_INGEST, Manifest

VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".webm", ".flv", ".ts", ".avi", ".m4v", ".mpg", ".mpeg"}


class IngestError(RuntimeError):
    pass


def iter_dir(root: Path) -> Iterable[Path]:
    if not root.exists():
        raise IngestError(f"source dir not found: {root}")
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            yield path


def read_urls(path: Path) -> list[str]:
    if not path.exists():
        raise IngestError(f"url list not found: {path}")
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line)
    return urls


def fetch_url(url: str, dest: Path, cfg: Config) -> Path:
    """Pull a stream URL to a container with stream copy. Resumable via .part rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    last: Exception | None = None
    for attempt in range(1, cfg.ingest.urls.retries + 1):
        try:
            media.run(
                [
                    media.ffmpeg_bin(), "-v", "warning", "-y",
                    "-reconnect", "1", "-reconnect_streamed", "1",
                    "-reconnect_delay_max", "10",
                    "-i", url, "-c", "copy", str(partial),
                ]
            )
            if partial.exists() and partial.stat().st_size > 0:
                partial.replace(dest)
                return dest
        except media.ToolError as exc:
            last = exc
        partial.unlink(missing_ok=True)
        if attempt < cfg.ingest.urls.retries:
            time.sleep(cfg.ingest.urls.retry_delay_s)
    raise IngestError(f"failed to fetch {url}: {last}")


def gate(path: Path, cfg: Config) -> tuple[bool, str, dict]:
    """Length/resolution gate. Free-tier captures bottom out around 480p."""
    try:
        info = media.probe(path)
    except media.ToolError:
        return False, "unreadable", {}

    vs = media.video_stream(info)
    if vs is None:
        return False, "no video stream", {}

    width, height = media.frame_size(info)
    duration = media.duration_s(info)

    if height < cfg.ingest.min_height:
        return False, f"height {height} < {cfg.ingest.min_height}", info
    if cfg.ingest.max_height and height > cfg.ingest.max_height:
        return False, f"height {height} > {cfg.ingest.max_height}", info
    if duration < cfg.ingest.min_duration_s:
        return False, f"duration {duration:.0f}s < {cfg.ingest.min_duration_s:.0f}s", info
    if not media.audio_stream(info):
        return False, "no audio track", info
    return True, "", info


def normalize(src: Path, dest: Path, cfg: Config) -> None:
    """Constant-fps, capped height, near-lossless intermediate. Deletes on failure."""
    width, height = media.frame_size(media.probe(src))
    target_h = min(height, cfg.ingest.max_height)
    scale = f"scale=-2:{target_h}"
    vf = (
        f"fps={cfg.ingest.normalize_fps},"
        f"{scale},"
        "cropdetect=limit=24:round=2:reset=0,setsar=1"
    )
    cmd = [
        media.ffmpeg_bin(), "-v", "warning", "-y", "-i", str(src),
        "-vf", vf,
        "-c:v", cfg.ingest.codec, "-crf", str(cfg.ingest.crf), "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "192k", "-ac", "2",
        "-movflags", "+faststart", str(dest),
    ]
    try:
        media.run(cmd)
    except media.ToolError:
        dest.unlink(missing_ok=True)
        raise


def ingest_source(path: Path, cfg: Config, manifest: Manifest, seen: set[str]) -> Path | None:
    digest = dedupe.content_hash(path)
    if cfg.ingest.dedupe.enabled and digest in seen:
        manifest.append({"stage": STAGE_INGEST, "kind": KIND_REJECT, "hash": digest,
                         "path": str(path), "reason": "duplicate content"})
        return None
    seen.add(digest)

    ok, reason, info = gate(path, cfg)
    if not ok:
        manifest.append({"stage": STAGE_INGEST, "kind": KIND_REJECT, "hash": digest,
                         "path": str(path), "reason": reason})
        return None

    dest = cfg.paths.normalized / f"{digest[:16]}.mp4"
    if not dest.exists():
        normalize(path, dest, cfg)

    decision = decide_chat(dest, cfg)
    manifest.append({
        "stage": STAGE_INGEST, "kind": KIND_NORMALIZED, "hash": digest,
        "path": str(dest), "origin": str(path),
        "duration_s": media.duration_s(info),
        "width": media.frame_size(info)[0], "height": media.frame_size(info)[1],
        "chat": {"present": decision.present, "score": round(decision.score, 3),
                 "region": decision.region, "side": decision.side,
                 "reason": decision.reason, "action": cfg.chat.action},
    })
    return dest


def decide_chat(path: Path, cfg: Config) -> chat.ChatDecision:
    if cfg.chat.mode == "off":
        return chat.ChatDecision(False, 0.0, None, None, "mode=off")
    if cfg.chat.mode == "absent":
        return chat.ChatDecision(False, 0.0, None, None, "mode=absent")
    if cfg.chat.mode == "present":
        width, height = media.frame_size(media.probe(path))
        region = chat.clamp_region(cfg.chat.region or [0, 0, 1, 1], width, height)
        return chat.ChatDecision(True, 1.0, region, "manual", "mode=present")
    return chat.detect(path, cfg.chat.min_score)


def run(from_dir: Path | None, url_list: Path | None, cfg: Config) -> int:
    cfg.paths.ensure()
    manifest = Manifest(cfg.paths.manifest)
    seen = manifest.hashes(STAGE_INGEST)
    rejected = set(manifest.rejected(STAGE_INGEST))
    fetched = manifest.done_paths("normalized", STAGE_INGEST)

    count = 0
    if url_list:
        for index, url in enumerate(read_urls(url_list)):
            key = dedupe.hash_text(url)
            if key in rejected:
                continue
            dest = cfg.paths.sources / f"{key[:16]}.mkv"
            if dest.exists() or any(p.endswith(dest.name) for p in fetched):
                continue
            try:
                fetch_url(url, dest, cfg)
            except IngestError as exc:
                manifest.append({"stage": STAGE_INGEST, "kind": KIND_REJECT, "hash": key,
                                 "path": url, "reason": str(exc)})
                continue
            count += 1

    if from_dir:
        for path in iter_dir(from_dir):
            if ingest_source(path, cfg, manifest, seen) is not None:
                count += 1

    return count


def cleanup_raw(cfg: Config) -> int:
    """Delete source copies that are safely normalised."""
    removed = 0
    for record in Manifest(cfg.paths.manifest).of_kind(KIND_NORMALIZED, STAGE_INGEST):
        origin = Path(record.get("origin", ""))
        if origin.is_file() and origin.is_relative_to(cfg.paths.sources):
            origin.unlink()
            removed += 1
    return removed
