"""Sampling: prompt (and optional image/audio) to a short clip."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from . import config
from .train import models


def build_command(cfg: config.Config, entry: dict, prompt: str, out: Path) -> list[str]:
    infer = cfg.get("infer") or {}
    values = {
        "base": entry.get("repo", entry["key"]),
        "prompt": prompt,
        "out": str(out),
        "frames": str(int(infer.get("length_frames", 81))),
        "fps": str(int(infer.get("fps", 16))),
        "resolution": str(int((cfg.get("train") or {}).get("resolution", 480))),
    }
    template = entry.get("sample_cmd") or "python sample.py --prompt {prompt} --out {out}"
    cmd = shlex.split(template.format(**values))
    return cmd


def run(
    cfg: config.Config,
    lora: str | None = None,
    init_image: str | None = None,
    audio: str | None = None,
) -> int:
    infer = cfg.get("infer") or {}
    prompt = (infer.get("prompt") or "").strip()
    if not prompt:
        print("empty prompt", file=sys.stderr)
        return 2

    key = infer.get("model") or (cfg.get("train") or {}).get("model")
    entry = models.resolve(str(key))
    lora_path = lora or infer.get("lora") or ""
    if not lora_path:
        print("warning: no LoRA set, sampling the base model", file=sys.stderr)

    out_dir = cfg.resolve_dir(infer.get("out_dir") or cfg.path("out") / "samples", "out/samples")
    out = out_dir / f"sample-{models.stamp()}.mp4"

    cmd = build_command(cfg, entry, prompt, out)
    if init_image:
        cmd += ["--init-image", init_image]
    if audio:
        cmd += ["--audio", audio]
    if lora_path:
        cmd += ["--lora", lora_path]

    print(" ".join(shlex.quote(part) for part in cmd))
    if entry.get("min_vram_gb", 0) > 0:
        entry_vram = float(entry["min_vram_gb"])
        try:
            from .train import backend as backend_mod

            report = backend_mod.build(cfg).probe()
            if report["vram_gb"] and report["vram_gb"] < entry_vram:
                print(
                    f"warning: {report['vram_gb']:.1f} GB available, {entry['key']} wants ~{entry_vram} GB",
                    file=sys.stderr,
                )
        except Exception:  # noqa: BLE001 - advisory only
            pass

    result = subprocess.run(cmd, check=False)
    if result.returncode == 0:
        print(f"wrote {out}")
    return result.returncode
