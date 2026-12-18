"""Inference: prompt (and optional audio take) -> clip with the trained LoRA."""

from __future__ import annotations

import time
from pathlib import Path

from ..config import Config
from ..manifest import Manifest
from ..train import models
from ..train.backend import build as build_backend


class InferError(RuntimeError):
    pass


def latest_lora(cfg: Config, model_key: str) -> Path:
    run_dir = cfg.paths.runs / model_key / "output"
    candidates = sorted(
        [p for p in run_dir.glob("*.safetensors")] + [p for p in run_dir.glob("*.pt")],
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise InferError(f"no LoRA weights in {run_dir} — train first")
    return candidates[-1]


def run(cfg: Config, prompt: str, model_key: str | None = None,
        out: Path | None = None, audio: Path | None = None) -> Path:
    key = model_key or cfg.infer.model
    spec = models.get(key)
    lora = latest_lora(cfg, key)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = out or (cfg.paths.out / f"{stamp}.mp4")
    dest.parent.mkdir(parents=True, exist_ok=True)

    values = {
        "prompt": prompt,
        "lora": str(lora),
        "output": str(dest),
        "negative": cfg.infer.negative_prompt,
        "resolution": cfg.infer.resolution,
        "frames": str(cfg.infer.frames),
        "guidance": str(cfg.infer.steps),
        "model_path": "",
    }
    cmd = spec.render(spec.infer_cmd, values)
    backend = build_backend("local", cfg, Manifest(cfg.paths.manifest))
    log = cfg.paths.out / f"{stamp}.log"
    code = backend.run(cmd, cfg.paths.root, log, cfg.paths.out)
    if code != 0 or not dest.exists():
        raise InferError(f"generation failed, see {log}")

    if audio:
        dest = mux_audio(dest, audio)

    Manifest(cfg.paths.manifest).append(
        {"stage": "infer", "kind": "clip", "path": str(dest), "prompt": prompt, "model": key}
    )
    return dest


def mux_audio(video: Path, audio: Path) -> Path:
    """Replace the track with an audio take; length follows the audio."""
    from .. import media

    out = video.with_name(f"{video.stem}_voiced{video.suffix}")
    media.run([
        media.ffmpeg_bin(), "-v", "error", "-y",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(out),
    ])
    return out
