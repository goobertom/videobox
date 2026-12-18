"""Prep: turn normalised captures into filtered, chat-handled training clips."""

from __future__ import annotations

from pathlib import Path

from .. import media
from ..config import Config
from ..manifest import KIND_AUDIO, KIND_CLIP, KIND_NORMALIZED, KIND_REJECT, STAGE_INGEST, STAGE_PREP, Manifest
from . import audio, clips, filters

AUDIT_HEADER = "file,chat_present,chat_score,side,action,region,kept,reason\n"


def audit_path(cfg: Config) -> Path:
    return cfg.paths.clips / "report.csv"


def write_audit(cfg: Config, rows: list[list[str]]) -> None:
    path = audit_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8").splitlines() if path.exists() else [AUDIT_HEADER.rstrip()]
    with path.open("w", encoding="utf-8") as fh:
        for line in existing[1:]:
            fh.write(line + "\n")
        for row in rows:
            fh.write(",".join(row) + "\n")


def quality_ok(clip: Path, cfg: Config) -> tuple[bool, str, list[float]]:
    from .. import dedupe, frames

    info = media.probe(clip)
    duration = media.duration_s(info)
    samples = frames.dump_gray(clip, frames.sync_times(duration, 5))

    if not samples:
        return False, "undecodable", []
    if frames.sharpness(samples) < cfg.prep.quality.min_sharpness:
        return False, "too soft", []
    level = frames.brightness(samples)
    if not cfg.prep.quality.min_brightness <= level <= cfg.prep.quality.max_brightness:
        return False, f"brightness {level:.2f}", []
    if cfg.prep.drop_static and frames.motion(samples) < cfg.prep.min_motion:
        return False, "static", []
    if media.bitrate_kbps(info) < cfg.prep.quality.min_bitrate_kbps:
        return False, "low bitrate", []

    sig = frames.signature(samples)
    del dedupe
    return True, "", sig


def near_duplicate(sig: list[float], accepted: list[list[float]], min_distance: float) -> bool:
    from ..dedupe import distance

    return any(distance(sig, other) < min_distance for other in accepted)


def cut(source: Path, dest: Path, start: float, length: float, chain: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    media.run(
        [
            media.ffmpeg_bin(), "-v", "error", "-y",
            "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(source),
            "-vf", chain, "-an",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-movflags", "+faststart", str(dest),
        ]
    )


def process_source(record: dict, cfg: Config, manifest: Manifest,
                   accepted: list[list[float]]) -> tuple[int, list[list[str]]]:
    source = Path(record["path"])
    rows: list[list[str]] = []
    if not source.exists():
        return 0, rows

    info = media.probe(source)
    width, height = media.frame_size(info)
    duration = media.duration_s(info)

    chat_meta = record.get("chat") or {}
    region = chat_meta.get("region")
    present = bool(chat_meta.get("present"))
    action = cfg.chat.action if present else "keep" if not region else cfg.chat.action

    chain, geom = filters.build(
        filters.Geom(width, height), region, action,
        cfg.chat.pad, cfg.chat.blur_sigma, cfg.prep.target_height,
    )

    cuts = clips.detect_scenes(source, cfg.prep.scene_threshold, duration)
    windows = clips.plan(duration, cuts, cfg.prep.clip_seconds,
                         cfg.prep.min_clip_seconds, cfg.prep.max_clip_seconds)

    made = 0
    for start, end in windows:
        length = end - start
        dest = cfg.paths.clips / f"{record['hash'][:12]}_{int(start * 1000):09d}.mp4"
        reason = ""
        if dest.exists():
            ok, sig = True, frames_sig(dest)
        else:
            try:
                cut(source, dest, start, length, chain)
            except media.ToolError as exc:
                rows.append(describe(record, present, action, region, False, f"cut failed: {exc}"))
                continue
            ok, reason, sig = quality_ok(dest, cfg)

        if not ok:
            dest.unlink(missing_ok=True)
            rows.append(describe(record, present, action, region, False, reason))
            continue

        if cfg.prep.dedupe.enabled and near_duplicate(sig, accepted, cfg.prep.dedupe.min_distance):
            dest.unlink(missing_ok=True)
            rows.append(describe(record, present, action, region, False, "near duplicate"))
            continue

        accepted.append(sig)
        if cfg.prep.keep_audio:
            wav = cfg.paths.audio / f"{dest.stem}.wav"
            if not wav.exists():
                audio.extract_wav(source, wav, start, length)
            manifest.append({"stage": STAGE_PREP, "kind": KIND_AUDIO, "hash": dest.stem, "path": str(wav)})

        manifest.append({
            "stage": STAGE_PREP, "kind": KIND_CLIP, "hash": dest.stem, "path": str(dest),
            "source": str(source), "start": start, "end": end,
            "width": geom.width, "height": geom.height,
            "chat_present": present, "chat_action": action,
        })
        rows.append(describe(record, present, action, region, True, ""))
        made += 1
    return made, rows


def frames_sig(clip: Path) -> list[float]:
    from .. import frames

    duration = media.duration_s(media.probe(clip))
    return frames.signature(frames.dump_gray(clip, frames.sync_times(duration, 3)))


def describe(record: dict, present: bool, action: str, region, kept: bool, reason: str) -> list[str]:
    chat_meta = record.get("chat") or {}
    geom = "-" if not region else f"{region[0]}|{region[1]}|{region[2]}|{region[3]}"
    return [
        Path(record["path"]).name,
        "1" if present else "0",        f"{float(chat_meta.get('score') or 0):.2f}",
        str(chat_meta.get("side") or "-"),
        action,
        geom,
        "1" if kept else "0",
        reason.replace(",", ";"),
    ]


def run(cfg: Config, dry_run: bool = False) -> int:
    cfg.paths.ensure()
    manifest = Manifest(cfg.paths.manifest)
    sources = [r for r in manifest.of_kind(KIND_NORMALIZED, STAGE_INGEST) if Path(r["path"]).exists()]

    if dry_run:
        for record in sources:
            meta = record.get("chat") or {}
            print(
                f"{Path(record['path']).name}  present={meta.get('present')} "
                f"score={float(meta.get('score') or 0):.2f} side={meta.get('side')} "
                f"region={meta.get('region')} -> action={cfg.chat.action}"
            )
        return len(sources)

    accepted: list[list[float]] = []
    total = 0
    rows: list[list[str]] = []
    for record in sources:
        made, source_rows = process_source(record, cfg, manifest, accepted)
        total += made
        rows.extend(source_rows)
        if cfg.dataset.max_clips and total >= cfg.dataset.max_clips:
            break

    if rows:
        write_audit(cfg, rows)
    return total
