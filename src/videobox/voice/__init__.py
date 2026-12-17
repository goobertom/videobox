"""Voice: slice speech from clip audio and drive a clone run."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..manifest import Manifest, STAGE_VOICE
from ..prep import audio


def prep(cfg: Config) -> int:
    cfg.paths.ensure()
    source_dir = cfg.paths.audio
    out_dir = cfg.paths.dataset / "voice"
    total = 0
    for wav in sorted(source_dir.glob("*.wav")):
        total += audio.slice_for_voice(
            wav, out_dir / wav.stem,
            cfg.voice.min_segment_s, cfg.voice.max_segment_s, cfg.voice.min_rms,
        )
    Manifest(cfg.paths.manifest).append(
        {"stage": STAGE_VOICE, "kind": "dataset", "path": str(out_dir), "segments": total}
    )
    return total


def train(cfg: Config, model: str = "xtts-v2") -> int:
    """Delegate to an external clone trainer; the CLI is model specific by design."""
    from ..train.backend import build
    from .tp_commands import TRAINERS, UnknownTrainer

    if model not in TRAINERS:
        raise UnknownTrainer(f"unknown voice model {model!r}; have {', '.join(TRAINERS)}")

    dataset = cfg.paths.dataset / "voice"
    if not dataset.exists() or not any(dataset.rglob("*.wav")):
        raise RuntimeError("no voice segments — run `videobox voice prep` first")

    output = cfg.paths.runs / f"voice-{model}"
    output.mkdir(parents=True, exist_ok=True)
    cmd = TRAINERS[model](dataset, output)
    backend = build(cfg.voice.backend, cfg, Manifest(cfg.paths.manifest))
    return backend.run(cmd, output, output / "train.log", output)


def speak(cfg: Config, text: str, model: str = "xtts-v2") -> Path:
    """Text -> wav for use as an inference audio take."""
    from ..train.backend import build
    from .tp_commands import SYNTHS

    out = cfg.paths.out / f"voice-{len(text)}-{abs(hash(text)) % 10000}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    backend = build("local", cfg, None)
    backend.run(SYNTHS[model](cfg.paths.runs / f"voice-{model}" / "train", text, out),
                cfg.paths.out, cfg.paths.out / "voice.log", cfg.paths.out)
    return out
