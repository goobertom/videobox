"""Prep: cut sources into clips, gate quality, handle chat and music."""

from __future__ import annotations

import json
from pathlib import Path

from .. import dedupe, frames
from ..manifest import Manifest
from ..media import MediaError, require_tools
from . import audio, clips, filters


def _seen_signatures(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def run(cfg, dry_run: bool = False) -> int:
    require_tools()
    prep = cfg.get("prep") or {}
    manifest = Manifest(cfg.path("data") / "manifest.jsonl")
    root = cfg.resolve_dir(cfg.path("data") / "clips", "data/clips")
    audio_root = cfg.resolve_dir(cfg.path("data") / "audio", "data/audio")
    signatures = _seen_signatures(cfg.path("data") / "signatures.jsonl")

    limit = int(prep.get("max_clips_per_source") or 100)
    length = float(prep.get("clip_seconds") or 8.0)
    minimum = float(prep.get("min_clip_seconds") or 3.0)
    max_distance = float((prep.get("dedupe") or {}).get("max_distance") or 0.05)

    kept = rejected = 0
    for record in list(manifest.records("ingest")):
        if record.get("status") != "ok":
            continue
        source = Path(record["path"])
        if not source.exists():
            continue
        model = record.get("model") or "unknown"
        edge = record.get("chat_band") or "none"
        music = bool(record.get("music"))
        music_mode = audio.mode(cfg, music)

        if music_mode == "reject":
            manifest.append({"path": str(source), "kind": "source", "stage": "prep",
                             "status": "rejected:music", "model": model,
                             "source_kind": record.get("source_kind")})
            rejected += 1
            continue

        facts = {
            "width": int(record.get("width") or 0),
            "height": int(record.get("height") or 0),
        }
        windows = clips.plan(
            float(record.get("duration") or 0),
            clips.boundaries(source, float(prep.get("scene_threshold") or 0.3)),
            length, minimum, limit,
        )
        if dry_run:
            print(f"{source.name}: {len(windows)} windows, chat={edge}, music={music}")

        has_chat = bool(record.get("has_chat"))
        for index, (start, end) in enumerate(windows):
            span = end - start
            sample = frames.sample(source, count=4)
            reason = filters.quality_reject(sample, cfg, span)
            signature = frames.signature(sample)
            if reason:
                rejected += 1
                if not dry_run:
                    manifest.append({
                        "path": str(source), "kind": "source", "stage": "prep",
                        "status": f"rejected:{reason}", "model": model,
                        "start": start, "end": end,
                    })
                continue
            if any(dedupe.distance(signature, other.get("sig") or []) < max_distance for other in signatures):
                rejected += 1
                if not dry_run:
                    manifest.append({
                        "path": str(source), "kind": "source", "stage": "prep",
                        "status": "rejected:near-duplicate", "model": model,
                        "start": start, "end": end,
                    })
                continue

            stem = f"{model}__{source.stem}__{index:04d}"
            clip_path = root / model / f"{stem}.mp4"
            audio_path = audio_root / model / f"{stem}.wav"
            if dry_run:
                kept += 1
                continue

            try:
                if edge == "none" or (prep.get("chat") or {}).get("mode") in (None, "keep"):
                    clips.cut(source, clip_path, start, end)
                else:
                    filters.apply(cfg, source, clip_path, facts, edge, start, end)
            except MediaError as exc:
                manifest.append({"path": str(source), "kind": "source", "stage": "prep",
                                 "status": f"failed:{exc}"[:120], "model": model,
                                 "start": start, "end": end})
                continue

            extracted = None
            if audio.strip(cfg) and music_mode not in {"mute", "reject"}:
                try:
                    extracted = audio.extract(
                        source, audio_path, start, end,
                        int((prep.get("audio") or {}).get("sample_rate") or 44100),
                    )
                except MediaError:
                    extracted = None

            signatures.append({"clip": str(clip_path), "sig": signature})
            with (cfg.path("data") / "signatures.jsonl").open("a") as fh:
                fh.write(json.dumps({"clip": str(clip_path), "sig": signature}) + "\n")

            manifest.append({
                "path": str(clip_path),
                "kind": "clip",
                "stage": "prep",
                "status": "ok",
                "source": str(source),
                "source_kind": record.get("source_kind") or "primary",
                "model": model,
                "chat_band": edge,
                "has_chat": has_chat,
                "music": music_mode in {"mute", "reject"},
                "music_score": record.get("music_score"),
                "duration": round(span, 3),
                "width": facts["width"],
                "height": facts["height"],
                "start": start,
                "end": end,
                "audio_path": str(extracted) if extracted else None,
            })
            kept += 1

    print(f"prep {'(dry run) ' if dry_run else ''}done: {kept} kept, {rejected} rejected")
    return 0
