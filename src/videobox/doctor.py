"""Environment and asset checks."""

from __future__ import annotations

import importlib.util
import shutil
import sys

from . import config
from .train import models


def run(cfg: config.Config) -> int:
    problems = 0

    for tool in ("ffmpeg", "ffprobe"):
        state = shutil.which(tool)
        print(f"{tool:<10} {state or 'MISSING'}")
        problems += 0 if state else 1

    have_torch = importlib.util.find_spec("torch") is not None
    print(f"torch      {'installed' if have_torch else 'not installed (needed for train/infer)'}")

    backend = (cfg.get("train") or {}).get("backend", "local")
    if backend == "remote":
        host = (cfg.get("train") or {}).get("remote", {}).get("host")
        print(f"backend    remote -> {host or 'NO HOST SET'}")
        problems += 0 if host else 1
        if not shutil.which("rsync"):
            print("rsync      MISSING")
            problems += 1
    else:
        try:
            from .train import backend as backend_mod

            report = backend_mod.build(cfg).probe()
            print(f"backend    local ({report['device']}, {report['vram_gb']:.1f} GB)")
        except Exception as exc:  # noqa: BLE001 - doctor reports, never raises
            print(f"backend    local (probe failed: {exc})")

    key = (cfg.get("train") or {}).get("model")
    if key:
        entry = models.resolve(str(key))
        print(f"model      {entry['key']} ({entry['family']}, needs ~{entry['min_vram_gb']} GB)")

    for name in ("paths",):
        print(f"{name}.data {cfg.path('data')}")

    voice = (cfg.get("voice") or {}).get("mode", "off")
    if voice != "off":
        from .voice.tp_commands import SYNTHS

        print(f"voice      {voice} via {SYNTHS.get((cfg.get('voice') or {}).get('model'), 'unknown')[:40]}")

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(run(config.load("config.yaml")))
