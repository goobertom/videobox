"""Voice clone: curate clean speech, then hand off to a TTS trainer."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from . import config
from .manifest import Manifest
from .tp_commands import SYNTHS, prepare_command, train_command


def clean_samples(cfg: config.Config, manifest: Manifest) -> list[dict]:
    """Clips with speech, no background music, no chat overlay."""
    voice = cfg.get("voice") or {}
    minimum = float(voice.get("min_clip_seconds", 4.0))
    picked = []
    for record in manifest.records():
        if record.get("stage") != "prep" or record.get("status") != "ok":
            continue
        if record.get("has_chat"):
            continue
        if record.get("music"):
            continue
        if float(record.get("duration", 0)) < minimum:
            continue
        if not record.get("audio_path"):
            continue
        if float(record.get("rms", 1.0)) < 0.01:
            continue
        picked.append(record)
    return picked


def run(cfg: config.Config, mode: str = "prepare") -> int:
    voice = cfg.get("voice") or {}
    engine = SYNTHS.get(voice.get("model") or "piper")
    if not engine:
        print(f"unknown voice model {voice.get('model')!r}", file=sys.stderr)
        return 2

    manifest = Manifest(cfg.path("data") / "manifest.jsonl")
    samples = clean_samples(cfg, manifest)
    if not samples:
        print("no clean speech clips; run prep with music.mode and chat handled first", file=sys.stderr)
        return 1

    root = cfg.resolve_dir(cfg.path("data") / "voice", "data/voice")
    listing = root / "samples.jsonl"
    with listing.open("w") as fh:
        for record in samples:
            fh.write(json.dumps({"audio": record["audio_path"], "text": ""}) + "\n")
    print(f"{len(samples)} clean clips -> {listing}")

    if mode == "prepare":
        return 0

    staging = root / "staging"
    staging.mkdir(exist_ok=True)
    for record in samples:
        src = Path(record["audio_path"])
        if src.exists():
            target = staging / src.name
            if not target.exists():
                target.write_bytes(src.read_bytes())

    cmd = shlex.split(train_command(engine, str(staging), str(root / "checkpoints")))
    print(" ".join(shlex.quote(part) for part in cmd))
    return subprocess.run(cmd, check=False).returncode
