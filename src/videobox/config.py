"""Config loading and validation. One YAML file drives every stage."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path("config.yaml")

CHAT_MODES = ("auto", "present", "absent", "off")
CHAT_ACTIONS = ("crop", "blur", "mask", "keep")
BACKENDS = ("local", "remote")


class ConfigError(Exception):
    pass


def _check_choice(value: str, allowed: tuple[str, ...], label: str) -> None:
    if value not in allowed:
        raise ConfigError(f"{label}={value!r} not one of {', '.join(allowed)}")


@dataclass
class Paths:
    root: Path = Path("data")
    sources: Path = Path("data/sources")
    raw: Path = Path("data/raw")
    normalized: Path = Path("data/normalized")
    clips: Path = Path("data/clips")
    audio: Path = Path("data/audio")
    dataset: Path = Path("data/dataset")
    runs: Path = Path("runs")
    out: Path = Path("out")

    @property
    def urls(self) -> Path:
        return self.sources / "urls.txt"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.jsonl"

    @property
    def dirs(self) -> list[Path]:
        return [
            self.root, self.sources, self.raw, self.normalized,
            self.clips, self.audio, self.dataset, self.runs, self.out,
        ]

    def ensure(self) -> None:
        for d in self.dirs:
            d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def build(cls, data: dict[str, Any] | None) -> "Paths":
        out = cls()
        for key, value in (data or {}).items():
            if key not in cls.__dataclass_fields__:
                raise ConfigError(f"unknown paths key: {key}")
            setattr(out, key, Path(value))
        out.ensure()
        return out


@dataclass
class DedupeConfig:
    enabled: bool = True
    min_distance: float = 0.004


@dataclass
class UrlConfig:
    retries: int = 3
    retry_delay_s: float = 20.0


@dataclass
class IngestConfig:
    min_duration_s: float = 600.0
    min_height: int = 480
    max_height: int = 1080
    normalize_fps: float = 30.0
    codec: str = "libx264"
    crf: int = 16
    dedupe: DedupeConfig = field(default_factory=DedupeConfig)
    urls: UrlConfig = field(default_factory=UrlConfig)


@dataclass
class ChatConfig:
    mode: str = "auto"
    action: str = "crop"
    region: list[int] | None = None
    min_score: float = 0.55
    blur_sigma: int = 12
    pad: int = 0

    def validate(self) -> None:
        _check_choice(self.mode, CHAT_MODES, "chat.mode")
        _check_choice(self.action, CHAT_ACTIONS, "chat.action")
        if self.mode == "present" and not self.region:
            raise ConfigError("chat.mode=present requires chat.region [x,y,w,h]")
        if self.region is not None:
            if len(self.region) != 4 or any(int(v) < 0 for v in self.region):
                raise ConfigError("chat.region must be four non-negative ints [x,y,w,h]")
            if self.region[2] == 0 or self.region[3] == 0:
                raise ConfigError("chat.region width and height must be non-zero")
            self.region = [int(v) for v in self.region]


@dataclass
class QualityConfig:
    min_sharpness: float = 60.0
    min_bitrate_kbps: float = 900.0
    min_brightness: float = 0.08
    max_brightness: float = 0.94


@dataclass
class PrepConfig:
    clip_seconds: float = 5.0
    min_clip_seconds: float = 3.0
    max_clip_seconds: float = 8.0
    target_height: int = 640
    scene_threshold: float = 0.35
    drop_static: bool = True
    min_motion: float = 0.015
    quality: QualityConfig = field(default_factory=QualityConfig)
    dedupe: DedupeConfig = field(default_factory=DedupeConfig)
    keep_audio: bool = True

    def validate(self) -> None:
        if self.min_clip_seconds > self.max_clip_seconds:
            raise ConfigError("prep.min_clip_seconds exceeds max_clip_seconds")
        if not self.min_clip_seconds <= self.clip_seconds <= self.max_clip_seconds:
            raise ConfigError("prep.clip_seconds outside min/max bounds")
        if self.target_height < 64:
            raise ConfigError("prep.target_height too small")


@dataclass
class DatasetConfig:
    captioner: str = "template"
    vlm_model: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    frames_per_clip: int = 3
    blend_chat_subtitles: bool = False
    val_fraction: float = 0.08
    max_clips: int = 0

    def validate(self) -> None:
        _check_choice(self.captioner, ("template", "vlm"), "dataset.captioner")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ConfigError("dataset.val_fraction must be in [0, 1)")


@dataclass
class TrainConfig:
    backend: str = "local"
    model: str = "wan2.1-t2v-1.3b"
    rank: int = 32
    learning_rate: float = 1.0e-4
    max_steps: int = 3000
    batch_size: int = 1
    grad_accum: int = 4
    checkpoint_every: int = 250
    keep_checkpoints: int = 3
    mixed_precision: str = "bf16"
    seed: int = 0
    device: str = "auto"
    offload: str = "auto"

    def validate(self) -> None:
        _check_choice(self.backend, BACKENDS, "train.backend")
        _check_choice(self.device, ("auto", "cuda", "mps", "cpu"), "train.device")
        _check_choice(self.offload, ("auto", "none", "model", "sequential"), "train.offload")
        _check_choice(self.mixed_precision, ("bf16", "fp16", "fp32"), "train.mixed_precision")
        if self.max_steps <= 0 or self.batch_size <= 0 or self.grad_accum <= 0:
            raise ConfigError("train steps/batch/grad_accum must be positive")


@dataclass
class InferConfig:
    model: str = "wan2.1-t2v-1.3b"
    frames: int = 81
    resolution: str = "640x368"
    fps: int = 16
    steps: int = 30
    guidance: float = 5.0
    seed: int | None = None
    negative_prompt: str = "blurry, watermark, distorted hands"


@dataclass
class VoiceConfig:
    enabled: bool = False
    min_segment_s: float = 4.0
    max_segment_s: float = 12.0
    min_rms: float = 0.01
    backend: str = "local"

    def validate(self) -> None:
        _check_choice(self.backend, BACKENDS, "voice.backend")
        if self.min_segment_s > self.max_segment_s:
            raise ConfigError("voice.min_segment_s exceeds max_segment_s")


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    chat: ChatConfig = field(default_factory=ChatConfig)
    prep: PrepConfig = field(default_factory=PrepConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)

    def validate(self) -> None:
        self.chat.validate()
        self.prep.validate()
        self.dataset.validate()
        self.train.validate()
        self.voice.validate()


SECTION_TYPES = {
    "paths": Paths,
    "ingest": IngestConfig,
    "chat": ChatConfig,
    "prep": PrepConfig,
    "dataset": DatasetConfig,
    "train": TrainConfig,
    "infer": InferConfig,
    "voice": VoiceConfig,
}


def _fill(section: Any, data: dict[str, Any], label: str) -> Any:
    for key, value in (data or {}).items():
        if key not in section.__dataclass_fields__:
            raise ConfigError(f"unknown {label} key: {key}")
        current = getattr(section, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            setattr(section, key, _fill(type(current)(), value, f"{label}.{key}"))
        else:
            setattr(section, key, value)
    return section


def load(path: Path | str | None = None) -> Config:
    cfg_path = Path(path or os.environ.get("VIDEOBOX_CONFIG") or DEFAULT_CONFIG)
    if not cfg_path.exists():
        if path:
            raise ConfigError(f"config not found: {cfg_path}")
        cfg = Config()
        cfg.paths = Paths.build({})
        cfg.validate()
        return cfg

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    cfg = Config()
    for section, payload in raw.items():
        cls = SECTION_TYPES.get(section)
        if cls is None:
            raise ConfigError(f"unknown config section: {section}")
        if section == "paths":
            cfg.paths = Paths.build(payload)
        else:
            setattr(cfg, section, _fill(cls(), payload, section))
    cfg.validate()
    return cfg
