"""Layered config: built-in defaults <- YAML file <- explicit overrides.

Sections are attribute-accessible. Unknown keys read as ``None`` instead of
raising, so a hand-edited file missing a field degrades gracefully.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "paths": {"data": "data", "runs": "runs", "out": "out"},
    "ingest": {
        "sources": [],
        "urls": "",
        "out_dir": "data/sources",
        "min_duration": 120.0,
        "min_width": 640,
        "min_height": 480,
        "min_bitrate": 600,
        "hash_dedupe": True,
        "on_duplicate": "skip",
        "identity": {
            "mode": "filename",
            "mapping": {},
            "default_model": "unknown",
            "match_threshold": 0.82,
        },
        "fetch": {"retries": 3, "timeout": 60, "cookies": "", "user_agent": ""},
    },
    "prep": {
        "clip_seconds": 8.0,
        "max_clips_per_source": 400,
        "scene_threshold": 0.32,
        "min_clip_seconds": 3.0,
        "blur": {"min_laplacian": 55.0},
        "bitrate": {"min_kbps": 500},
        "motion": {"min": 0.004, "max": 0.55},
        "dedupe": {"max_distance": 0.055},
        "chat": {"mode": "crop", "min_score": 0.55, "blur_scale": 0.35},
        "music": {"mode": "flag"},
        "audio": {"enabled": True, "sample_rate": 44100, "min_rms": 0.008},
    },
    "dataset": {
        "out_dir": "data/dataset",
        "caption": {"mode": "template", "template": "", "vlm_command": "", "max_clips": 0},
        "split": {"val_fraction": 0.05, "seed": 1337},
        "strength": {"primary": 1.0, "supplement": 0.6},
        "min_clip_seconds": 3.0,
    },
    "train": {
        "backend": "local",
        "model": "wan21-t2v-1.3b",
        "steps": 3000,
        "learning_rate": 1e-4,
        "rank": 32,
        "resolution": 480,
        "checkpoint_every": 200,
        "resume": True,
        "seed": 1337,
        "local": {"min_vram_gb": 12.0, "allow_mps": True, "offload": "auto"},
        "remote": {
            "host": "",
            "user": "",
            "port": 22,
            "key": "",
            "workdir": "/workspace/videobox",
            "poll_seconds": 120,
            "keep_remote": False,
        },
    },
    "infer": {
        "model": "wan21-t2v-1.3b",
        "lora": "",
        "length_frames": 81,
        "fps": 16,
        "prompt": "",
    },
    "voice": {"mode": "off", "min_clip_seconds": 4.0, "model": "piper"},
}


class Section(dict):
    """dict with attribute access, recursive."""

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        super().__init__()
        for key, value in (data or {}).items():
            self[key] = _wrap(value)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self:
            return self[name]
        return None

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = _wrap(value)

    def merged(self, other: dict[str, Any]) -> "Section":
        out = Section(dict(self))
        for key, value in other.items():
            if isinstance(value, dict) and isinstance(out.get(key), Section):
                out[key] = out[key].merged(value)
            else:
                out[key] = _wrap(value)
        return out


def _wrap(value: Any) -> Any:
    if isinstance(value, dict) and not isinstance(value, Section):
        return Section(value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


class Config(Section):
    source: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        data = copy.deepcopy(DEFAULTS)
        cfg = cls(data)
        if path:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"config not found: {p}")
            raw = yaml.safe_load(p.read_text()) or {}
            if not isinstance(raw, dict):
                raise ValueError("config root must be a mapping")
            cfg = cls(DEFAULTS).merged(raw)
            cfg.source = p
        _expand_env(cfg)
        return cfg

    # convenience lookups used across modules
    def path(self, key: str) -> Path:
        base = self.get("paths") or Section()
        value = base.get(key) or key
        return Path(os.path.expanduser(str(value)))

    def resolve_dir(self, value: str | None, fallback: str) -> Path:
        raw = value or fallback
        p = Path(os.path.expanduser(str(raw)))
        if not p.is_absolute():
            p = Path.cwd() / p
        p.mkdir(parents=True, exist_ok=True)
        return p


def _expand_env(cfg: Section) -> None:
    for key, value in cfg.items():
        if isinstance(value, Section):
            _expand_env(value)
        elif isinstance(value, str) and "$" in value:
            cfg[key] = os.path.expandvars(value)
        elif isinstance(value, list):
            cfg[key] = [
                os.path.expandvars(item) if isinstance(item, str) else item for item in value
            ]


def load(path: str | Path | None = None) -> Config:
    return Config.load(path)
