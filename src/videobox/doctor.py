"""Preflight: ffmpeg, disk, GPU/VRAM. Run before spending any time or money."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from . import media
from .config import Config

MIN_PY = (3, 10)
MIN_FREE_GB = 20
TRAIN_VRAM_GB = 12


def _ok(label: str, detail: str) -> tuple[bool, str]:
    return True, f"ok    {label}: {detail}"


def _bad(label: str, detail: str) -> tuple[bool, str]:
    return False, f"FAIL  {label}: {detail}"


def _warn(label: str, detail: str) -> tuple[bool, str]:
    return True, f"warn  {label}: {detail}"


def check_python() -> tuple[bool, str]:
    if sys.version_info[:2] < MIN_PY:
        return _bad("python", f"{sys.version.split()[0]}, need {MIN_PY[0]}.{MIN_PY[1]}+")
    return _ok("python", sys.version.split()[0])


def check_ffmpeg() -> list[tuple[bool, str]]:
    out: list[tuple[bool, str]] = []
    for name, resolver in (("ffmpeg", media.ffmpeg_bin), ("ffprobe", media.ffprobe_bin)):
        try:
            path = resolver()
        except Exception as exc:  # noqa: BLE001 - report, never raise
            out.append(_bad(name, str(exc)))
            continue
        if not shutil.which(path) and not Path(path).exists():
            out.append(_bad(name, f"not executable: {path}"))
            continue
        out.append(_ok(name, path))
    return out


def check_disk(cfg: Config) -> tuple[bool, str]:
    root = Path(cfg.paths.root)
    probe = root if root.exists() else Path.cwd()
    free_gb = shutil.disk_usage(probe).free / 1e9
    if free_gb < MIN_FREE_GB:
        return _bad("disk", f"{free_gb:.1f} GB free at {probe}, need {MIN_FREE_GB} GB")
    return _ok("disk", f"{free_gb:.1f} GB free at {probe}")


def check_gpu() -> list[tuple[bool, str]]:
    try:
        import torch
    except Exception:  # noqa: BLE001 - torch is optional for CPU-only stages
        return [_warn("torch", "not installed; CPU stages only")]
    out: list[tuple[bool, str]] = []
    if sys.platform == "darwin" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append(_warn("mps", "Apple GPU present; inference only"))
    if not torch.cuda.is_available():
        out.append(_warn("cuda", "no CUDA device visible"))
        return out
    out.append(_ok("cuda", torch.version.cuda or "?"))
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        vram = props.total_memory / 1e9
        line = f"{props.name}, {vram:.1f} GB"
        out.append(_ok("gpu", line) if vram >= TRAIN_VRAM_GB else _warn("gpu", line + " (too small to train)"))
    return out


def run(cfg: Config) -> int:
    results: list[tuple[bool, str]] = [check_python(), check_disk(cfg)]
    results += check_ffmpeg()
    results += check_gpu()
    for _, line in results:
        print(line)
    failures = sum(1 for ok, _ in results if not ok)
    print(f"\n{len(results) - failures} passed, {failures} failed")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    from . import config as config_mod

    parser = argparse.ArgumentParser(prog="videobox.doctor")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    try:
        cfg = config_mod.load(args.config)
    except Exception as exc:  # noqa: BLE001 - report, never raise
        print(f"FAIL  config: {exc}")
        return 1
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
