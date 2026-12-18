"""Scaffold a sample model workdir from a profile file, validating it as we go.

    python -m videobox.sample --list
    python -m videobox.sample --profile multi-source --out ./work

Profiles are full config.yaml files. Unknown keys are the main failure mode here
(a drifted profile fails silently at runtime), so this compares every key against
the real `Config` dataclasses and refuses to write a config that would not load.
Never overwrites an existing config.yaml without --force.
"""

from __future__ import annotations

import argparse
import dataclasses
import shutil
from pathlib import Path
from typing import Any

import yaml

from . import config as config_mod
from .config import Config, ConfigError

SAMPLE_DIR = Path(__file__).resolve().parent.parent.parent / "samples"
EXIT_BAD_PROFILE = 2


class ProfileError(RuntimeError):
    pass


def list_profiles() -> list[str]:
    if not SAMPLE_DIR.is_dir():
        return []
    return sorted(p.stem for p in SAMPLE_DIR.glob("*.yaml"))


def load_profile(name: str) -> dict[str, Any]:
    path = SAMPLE_DIR / f"{name}.yaml"
    if not path.exists():
        known = ", ".join(list_profiles()) or "none"
        raise ProfileError(f"unknown profile {name!r} (have: {known})")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ProfileError(f"{path} is not a mapping")
    return data


def _check_keys(section: str, value: Any, target: Any) -> list[str]:
    if not dataclasses.is_dataclass(target) or not isinstance(value, dict):
        return []
    allowed = {f.name for f in dataclasses.fields(target)}
    return [f"{section}.{key}" for key in value if key not in allowed]


def validate(data: dict[str, Any]) -> list[str]:
    """Return dotted keys that `Config` does not know about."""
    allowed = {f.name for f in dataclasses.fields(Config)}
    bad = [key for key in data if key not in allowed and key not in ("name", "notes", "expect", "source_kind")]
    for key, value in data.items():
        if key in allowed:
            bad += _check_keys(key, value, getattr(Config(), key, None))
    return bad


def _rewrite_urls(value: Any, names: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {k: _rewrite_urls(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [_rewrite_urls(v, names) for v in value]
    if isinstance(value, str) and value in names:
        return names[value]
    return value


def scaffold(profile: str, out: Path, force: bool = False) -> Path:
    data = load_profile(profile)
    bad = validate(data)
    if bad:
        raise ProfileError("profile uses keys this build does not know: " + ", ".join(sorted(bad)))

    target = out / "config.yaml"
    if target.exists() and not force:
        raise ProfileError(f"{target} exists, pass --force to overwrite")

    out.mkdir(parents=True, exist_ok=True)
    names: dict[str, str] = {}
    for entry in data.get("ingest", {}).get("sources", []) or []:
        for key in ("urls", "path"):
            ref = entry.get(key)
            if isinstance(ref, str) and (SAMPLE_DIR / ref).exists():
                shutil.copy2(SAMPLE_DIR / ref, out / ref)
                names[ref] = f"./{ref}"

    body = {k: v for k, v in data.items() if k not in ("name", "notes", "expect", "source_kind")}
    body = _rewrite_urls(body, names)
    target.write_text(yaml.safe_dump(body, sort_keys=False))

    try:
        config_mod.load(target)
    except ConfigError as exc:
        raise ProfileError(f"profile did not survive validation: {exc}") from exc
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="videobox.sample")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if args.list or not args.profile:
        for name in list_profiles():
            notes = (yaml.safe_load((SAMPLE_DIR / f"{name}.yaml").read_text()) or {}).get("notes", "")
            print(f"{name:14} {notes}")
        return 0
    if not args.out:
        parser.error("--out is required")

    try:
        target = scaffold(args.profile, args.out, args.force)
    except ProfileError as exc:
        print(f"error: {exc}")
        return EXIT_BAD_PROFILE
    print(f"wrote {target}")
    print("next: fill in the url lists, then run `videobox doctor`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
