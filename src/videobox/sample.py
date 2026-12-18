"""Scaffold a sample model workdir from a profile file.

Run as a module so it does not depend on the CLI wiring:

    python -m videobox.sample --list
    python -m videobox.sample --profile multi-source --out ./work

Never overwrites an existing config.yaml.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "samples"
BASE = ROOT / "config.example.yaml"


def load(name: str) -> dict:
    path = SAMPLES / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"no profile {name!r}; try --list")
    return yaml.safe_load(path.read_text())


def merge(base: dict, overlay: dict) -> dict:
    """Dicts merge recursively, lists and scalars replace."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def profiles() -> list[dict]:
    found = []
    for path in sorted(SAMPLES.glob("*.yaml")):
        found.append(yaml.safe_load(path.read_text()))
    return found


def run(name: str, out: Path) -> int:
    profile = load(name)
    base = yaml.safe_load(BASE.read_text())
    merged = merge(base, profile.get("overlay", {}))

    for sub in ("raw", "clips", "dataset", "runs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    config = out / "config.yaml"
    if config.exists():
        print(f"{config} exists, leaving it alone")
    else:
        config.write_text(yaml.safe_dump(merged, sort_keys=False))
        print(f"wrote {config}")

    for entry in merged.get("ingest", {}).get("sources", []):
        urls = entry.get("urls")
        if urls and (SAMPLES / urls).exists():
            shutil.copy2(SAMPLES / urls, out / urls)
            print(f"wrote {out / urls}")

    expect = profile.get("expect", {})
    print(f"\nprofile   {profile['name']}")
    print(f"persona   {profile['persona']}")
    print(f"shape     ~{expect.get('hours', '?')} h source -> ~{expect.get('clips', '?')} clips")
    print(f"why       {profile.get('notes', '').strip()}")
    print("\nnext:")
    print(f"  1. verify the URLs in the .txt files, then trim to what you own")
    print(f"  2. videobox ingest -c {config}")
    print(f"  3. videobox prep -c {config} --dry-run")
    print(f"  4. videobox dataset -c {config}")
    print(f"  5. videobox train -c {config} --backend {merged['train']['backend']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="videobox.sample")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--profile")
    ap.add_argument("--out", default="work")
    args = ap.parse_args(argv)

    if args.list or not args.profile:
        for profile in profiles():
            expect = profile.get("expect", {})
            print(f"{profile['name']:20} {profile['persona']:12} "
                  f"~{expect.get('hours', '?'):>4} h  {profile.get('notes', '').strip()}")
        return 0

    return run(args.profile, Path(args.out))


if __name__ == "__main__":
    sys.exit(main())
