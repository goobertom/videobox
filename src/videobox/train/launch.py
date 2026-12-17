"""Assemble a training run: config + dataset -> backend -> runner."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..manifest import Manifest, utc_now
from . import models
from .backend import build as build_backend


def run(cfg: Config, model_name: str | None = None) -> int:
    spec = models.load(cfg.train.model if not model_name else model_name)
    manifest = Manifest.load(cfg.dataset.dir / "manifest.json")

    graded = models.ready(manifest.rows(), spec, cfg.train.min_short_side)
    if not graded:
        print(
            f"no usable clips for {spec.name}.\n"
            f"  clips this model can train on: {spec.min_clips}+ at >={cfg.train.min_short_side}px\n"
            "  lower prep.target_short_side, or collect more footage"
        )
        return 2

    if len(graded) < spec.min_clips:
        print(
            f"warning: {len(graded)} clips for {spec.name}, below the {spec.min_clips} floor — "
            "still trainable, expect a loose likeness"
        )

    backend = build_backend(cfg.train, manifest)
    plan = backend.plan(spec)
    if cfg.train.dry_run:
        for line in plan:
            print(line)
        return 0

    run_dir = Path(cfg.train.out_dir) / f"{spec.name}-{utc_now()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    script = backend.render(spec, run_dir)
    (run_dir / "launch.sh").write_text(script)
    return backend.execute(script, run_dir, spec)
