"""Training launcher: dataset preflight, command assembly, checkpoint retention."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..manifest import Manifest
from . import backend as backends
from . import models

MIN_CLIPS = 20


class LaunchError(RuntimeError):
    pass


def preflight_dataset(cfg: Config) -> tuple[int, list[str]]:
    metadata = cfg.paths.dataset / "metadata.csv"
    if not metadata.exists():
        raise LaunchError("no metadata.csv — run `videobox dataset` first")

    rows = [line for line in metadata.read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    warnings = []
    if len(rows) < MIN_CLIPS:
        warnings.append(f"only {len(rows)} clips; {MIN_CLIPS}+ recommended for a usable LoRA")
    if any(not r.split(",")[1].strip() for r in rows if "," in r):
        warnings.append("some clips have empty captions")
    return len(rows), warnings


def trim_checkpoints(output: Path, keep: int) -> list[Path]:
    if keep <= 0:
        return []
    found = sorted(
        [p for p in output.glob("checkpoint-*") if p.is_dir()],
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else 0,
    )
    removed = []
    for old in found[:-keep]:
        import shutil

        shutil.rmtree(old, ignore_errors=True)
        removed.append(old)
    return removed


def values(spec: models.ModelSpec, cfg: Config, output: Path) -> dict[str, str]:
    return {
        "dataset": str(cfg.paths.dataset),
        "output": str(output),
        "rank": str(cfg.train.rank),
        "lr": f"{cfg.train.learning_rate:g}",
        "steps": str(cfg.train.max_steps),
        "batch": str(cfg.train.batch_size),
        "accum": str(cfg.train.grad_accum),
        "seed": str(cfg.train.seed),
        "resolution": spec.resolution,
        "frames": str(int(spec.clip_seconds * 16)),
        "prompt": "",
        "lora": "",
        "negative": "",
        "guidance": "",
        "model_path": "",
    }


def run(cfg: Config, model_key: str | None = None) -> int:
    key = model_key or cfg.train.model
    spec = models.get(key)
    cfg.paths.ensure()

    if cfg.prep.clip_seconds > spec.clip_seconds + 0.5:
        raise LaunchError(
            f"prep.clip_seconds={cfg.prep.clip_seconds} exceeds {key}'s {spec.clip_seconds}s window"
        )

    clip_count, warnings = preflight_dataset(cfg)

    manifest = Manifest(cfg.paths.manifest)
    runner = backends.build(cfg.train.backend, cfg, manifest)
    warnings.extend(runner.preflight(spec, cfg))

    run_dir = cfg.paths.runs / key
    output = run_dir / "output"
    output.mkdir(parents=True, exist_ok=True)
    log = run_dir / "train.log"

    cmd = spec.render(spec.train_cmd, values(spec, cfg, output))
    print(f"model      {key} ({spec.label})")
    print(f"backend    {runner.name}")
    print(f"clips      {clip_count}")
    print(f"output     {output}")
    for warning in warnings:
        print(f"warning    {warning}")
    print(f"command    {' '.join(cmd)}")

    code = runner.run(cmd, run_dir, log, output)
    runner.finish(output)

    removed = trim_checkpoints(output, cfg.train.keep_checkpoints)
    for path in removed:
        print(f"pruned     {path.name}")

    manifest.append({"stage": "train", "kind": "run", "model": key,
                     "backend": runner.name, "exit": code, "clips": clip_count})
    return code
