"""Model registry access and upstream command templates."""

from __future__ import annotations

import shlex
import time
from pathlib import Path

import yaml

REGISTRY = Path(__file__).resolve().parent.parent / "models.yaml"

TRAIN = {
    "wan21": "python train_lora.py --data {data} --base {repo} --steps {steps} --lr {lr} --rank {rank} --out {out}",
    "wan22": "python train_lora.py --data {data} --base {repo} --steps {steps} --lr {lr} --rank {rank} --out {out}",
    "ltx": "python train_lora.py --data {data} --base {repo} --steps {steps} --lr {lr} --rank {rank} --out {out}",
    "hunyuan": "python train_lora.py --data {data} --base {repo} --steps {steps} --lr {lr} --rank {rank} --out {out}",
}

SAMPLE = "python sample.py --base {base} --prompt {prompt} --frames {frames} --fps {fps} --height {resolution} --out {out}"


def _load() -> dict:
    if not REGISTRY.exists():
        return {"models": {}, "families": {}}
    return yaml.safe_load(REGISTRY.read_text()) or {"models": {}}


def available() -> list[dict]:
    data = _load()
    out = []
    for key, entry in (data.get("models") or {}).items():
        row = dict(entry)
        row["key"] = key
        row["repo"] = entry.get("repo", key)
        row["min_vram_gb"] = float(entry.get("min_vram_gb") or 0)
        row["note"] = entry.get("note", "")
        out.append(row)
    return sorted(out, key=lambda row: (row["min_vram_gb"], row["key"]))


def resolve(key: str) -> dict:
    entry = next((row for row in available() if row["key"] == key), None)
    if not entry:
        keys = ", ".join(row["key"] for row in available())
        raise SystemExit(f"unknown model {key!r}; choose one of: {keys}")
    return entry


def train_command(entry: dict, cfg, data: str, out: str) -> list[str]:
    train = cfg.get("train") or {}
    template = TRAIN.get(entry["family"], TRAIN["wan21"])
    return shlex.split(template.format(
        data=data,
        repo=entry["repo"],
        steps=int(train.get("steps") or 1000),
        lr=float(train.get("learning_rate") or 1e-4),
        rank=int(train.get("rank") or 32),
        out=out,
    ))


def sample_command(entry: dict) -> str:
    return SAMPLE


def supports_i2v(entry: dict) -> bool:
    return entry.get("kind") == "i2v"


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")
