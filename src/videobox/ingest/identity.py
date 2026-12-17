"""Attributing a recording to a model (persona) — the grouping key.

Without a reliable persona key you get a mushy LoRA of several people.
Modes: filename (parse the name), mapping (explicit table), sidecar (JSON).
Supplementary recordings of the same model resolve to the same key, so they
join the primary set instead of forming their own persona.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

SPLIT = re.compile(r"(?:__| - |_|\s{2,})")
DATE = re.compile(r"\d{4}[-_.]?\d{2}[-_.]?\d{2}")
TIME = re.compile(r"\b\d{2}[-_.:]?\d{2}[-_.:]?\d{2}\b")
NOISE = re.compile(r"(?i)\b(?:chaturbate|cb|rec|recording|full|part\d+|720p|1080p|hls|ts)\b")


def normalise(name: str) -> str:
    slug = name.lower().replace(".", " ")
    slug = NOISE.sub(" ", slug)
    slug = DATE.sub(" ", slug)
    slug = TIME.sub(" ", slug)
    slug = re.sub(r"[^a-z0-9]+", " ", slug)
    return " ".join(slug.split())


def from_filename(path: Path) -> tuple[str, float] | None:
    stem = path.stem
    parts = [p for p in SPLIT.split(stem) if p.strip()]
    if not parts:
        return None
    parts.sort(key=len, reverse=True)
    slug = normalise(parts[0])
    if len(slug) < 2:
        return None
    return slug.replace(" ", "-"), 0.7 if len(slug) >= 4 else 0.5


def from_sidecar(path: Path) -> tuple[str, float] | None:
    side = path.with_suffix(".json")
    if not side.exists():
        return None
    try:
        data = json.loads(side.read_text())
    except json.JSONDecodeError:
        return None
    model = data.get("model") or data.get("performer")
    if not model:
        return None
    return normalise(str(model)).replace(" ", "-"), float(data.get("confidence", 0.95))


def from_mapping(path: Path, mapping: dict[str, str]) -> tuple[str, float] | None:
    for pattern, model in mapping.items():
        if pattern.lower() in path.name.lower():
            return normalise(model).replace(" ", "-"), 0.99
    return None


def resolve(
    path: Path,
    mode: str,
    mapping: dict[str, str],
    default_model: str,
    threshold: float,
) -> tuple[str, str, float, bool]:
    """(model, mode_used, score, is_confident)."""
    candidates = []
    if mode == "sidecar":
        candidates.append(lambda: from_sidecar(path))
    if mapping:
        candidates.append(lambda: from_mapping(path, mapping))
    if mode == "filename":
        candidates.append(lambda: from_filename(path))

    for probe in candidates:
        found = probe()
        if found:
            model, score = found
            return model, mode, score, score >= threshold

    fallback = normalise(default_model).replace(" ", "-") or "unknown"
    return fallback, "default", 0.0, False
