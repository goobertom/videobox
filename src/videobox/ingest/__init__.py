"""Ingest: register sources, attribute a model, normalise, tag chat/music.

Sources can be primary (this model's own stream) or supplement (other
recordings of the same model — older streams, other sites, camera angle
variations). Supplements are tagged, never mixed into their own persona, and
enter the dataset at lower weight.
"""

from __future__ import annotations

import os
from pathlib import Path

from .. import dedupe, identity_probe
from ..manifest import Manifest
from ..media import MediaError, probe, require_tools, run
from ..music import analyse as analyse_music
from ..chat import detect as detect_chat
from .. import frames
from . import fetch, identity

VIDEO_SUFFIXES = {".mp4", ".mkv", ".flv", ".ts", ".mov", ".webm", ".avi", ".m4v"}


def collect(cfg) -> list[Path]:
    ingest = cfg.get("ingest") or {}
    found: list[Path] = []
    for entry in ingest.get("sources") or []:
        root = Path(os.path.expanduser(str(entry)))
        if root.is_file() and root.suffix.lower() in VIDEO_SUFFIXES:
            found.append(root)
        elif root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.suffix.lower() in VIDEO_SUFFIXES and path.is_file():
                    found.append(path)
    return found


def _gates(cfg, facts: dict) -> str | None:
    ingest = cfg.get("ingest") or {}
    if facts["duration"] < float(ingest.get("min_duration") or 0):
        return "too-short"
    if facts["width"] < int(ingest.get("min_width") or 0):
        return "too-narrow"
    if facts["height"] < int(ingest.get("min_height") or 0):
        return "too-short-video"
    if facts["bitrate_kbps"] and facts["bitrate_kbps"] < int(ingest.get("min_bitrate") or 0):
        return "low-bitrate"
    return None


def _normalise(cfg, source: Path, out_dir: Path) -> Path:
    prep = cfg.get("prep") or {}
    height = int((cfg.get("train") or {}).get("resolution") or 480)
    target = out_dir / f"{source.stem}.norm.mp4"
    if target.exists():
        return target
    vf = f"scale=-2:{height * 2}:flags=lanczos,fps=30,format=yuv420p"
    args = ["-i", str(source), "-vf", vf, "-c:v", "libx264", "-crf", "20", "-preset", "veryfast"]
    args += ["-c:a", "aac", "-b:a", "128k", "-ar", str(int((prep.get("audio") or {}).get("sample_rate") or 44100))]
    args += [str(target)]
    run(args)
    return target


def run(cfg, supplement: bool = False) -> int:
    require_tools()
    ingest = cfg.get("ingest") or {}
    idcfg = ingest.get("identity") or {}
    manifest = Manifest(cfg.path("data") / "manifest.jsonl")
    out_dir = cfg.resolve_dir(ingest.get("out_dir"), "data/sources")
    known = manifest.known_hashes()
    failures = 0

    urls = cfg.resolve_dir(None, "data") / "urls.txt"
    listed = Path(os.path.expanduser(str(ingest.get("urls") or ""))) if ingest.get("urls") else urls
    if ingest.get("urls") and listed.exists():
        for url in fetch.read_list(listed):
            got = fetch.fetch(
                url, out_dir,
                retries=int((ingest.get("fetch") or {}).get("retries") or 1),
                cookies=str((ingest.get("fetch") or {}).get("cookies") or ""),
                ua=str((ingest.get("fetch") or {}).get("user_agent") or ""),
            )
            if got:
                continue
            failures += 1
            manifest.append({"path": url, "kind": "source", "stage": "ingest", "status": "fetch-failed"})

    for source in collect(cfg):
        sha = dedupe.content_hash(source)
        if sha in known and (ingest.get("on_duplicate") or "skip") == "skip":
            manifest.append({
                "path": str(source), "kind": "source", "stage": "ingest",
                "status": "duplicate", "sha": sha,
            })
            continue

        facts = probe(source)
        if not facts:
            failures += 1
            manifest.append({"path": str(source), "kind": "source", "stage": "ingest",
                             "status": "unreadable", "sha": sha})
            continue

        rejection = _gates(cfg, facts)
        if rejection:
            manifest.append({
                "path": str(source), "kind": "source", "stage": "ingest",
                "status": f"rejected:{rejection}", "sha": sha, **{k: facts[k] for k in ("duration", "width", "height")},
            })
            continue

        model, used, score, confident = identity.resolve(
            source,
            str(idcfg.get("mode") or "filename"),
            dict(idcfg.get("mapping") or {}),
            str(idcfg.get("default_model") or "unknown"),
            float(idcfg.get("match_threshold") or 0.8),
        )
        if not confident:
            model = identity_probe.canonical(model, manifest.models())

        sample = frames.sample(source, count=6)
        edge, chat_score, rows = detect_chat(sample)
        music, music_score = analyse_music(source) if facts["has_audio"] else (False, 0.0)

        try:
            normalised = _normalise(cfg, source, out_dir)
        except MediaError as exc:
            failures += 1
            manifest.append({"path": str(source), "kind": "source", "stage": "ingest",
                             "status": f"normalise-failed:{exc}"[:120], "sha": sha, "model": model})
            continue

        known.add(sha)
        manifest.append({
            "path": str(normalised),
            "kind": "source",
            "stage": "ingest",
            "status": "ok",
            "source": str(source),
            "source_kind": "supplement" if supplement else "primary",
            "model": model,
            "identity_mode": used,
            "identity_score": score,
            "chat_band": edge,
            "has_chat": edge != "none" and chat_score >= float((cfg.get("prep") or {}).get("chat", {}).get("min_score") or 0.5),
            "music": music,
            "music_score": music_score,
            "sha": sha,
            **{k: facts[k] for k in ("duration", "width", "height", "bitrate_kbps", "fps")},
            "notes": f"chat_score={chat_score}",
        })
        print(f"{'SUPP' if supplement else 'OK  '} {source.name} -> {model} (music={music})")

    counts = manifest.counts()
    print(f"ingest done: {counts.get('ingest/ok', 0)} ok, {failures} failed")
    return 1 if failures and not counts.get("ingest/ok") else 0
