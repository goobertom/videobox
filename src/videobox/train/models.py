"""Model registry access — lets users swap base models without touching code."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

import yaml


class ModelError(RuntimeError):
    pass


@dataclass
class ModelSpec:
    key: str
    label: str
    repo: str
    vram_gb: float
    clip_seconds: float
    resolution: str
    train_cmd: list[str]
    infer_cmd: list[str]
    notes: str = ""

    def render(self, command: list[str], values: dict[str, Any]) -> list[str]:
        out = []
        for token in command:
            try:
                out.append(token.format(**values))
            except KeyError as exc:
                raise ModelError(f"unfilled placeholder {exc} in {self.key}") from exc
        return out


def load() -> dict[str, ModelSpec]:
    raw = yaml.safe_load(resources.files("videobox").joinpath("models.yaml").read_text(encoding="utf-8"))
    specs: dict[str, ModelSpec] = {}
    for key, entry in (raw or {}).items():
        specs[key] = ModelSpec(
            key=key,
            label=entry.get("label", key),
            repo=entry.get("repo", ""),
            vram_gb=float(entry.get("vram_gb", 0)),
            clip_seconds=float(entry.get("clip_seconds", 5)),
            resolution=str(entry.get("resolution", "640x368")),
            train_cmd=list(entry.get("train_cmd") or []),
            infer_cmd=list(entry.get("infer_cmd") or []),
            notes=entry.get("notes", ""),
        )
    if not specs:
        raise ModelError("model registry is empty")
    return specs


def get(key: str) -> ModelSpec:
    specs = load()
    if key not in specs:
        raise ModelError(f"unknown model {key!r}; available: {', '.join(sorted(specs))}")
    return specs[key]
