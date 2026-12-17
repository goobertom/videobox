"""Command line entry point."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import __version__, config, doctor


def _cfg(args: argparse.Namespace) -> config.Config:
    cfg = config.load(getattr(args, "config", None))
    for override in getattr(args, "set", None) or []:
        dotted, _, value = override.partition("=")
        node = cfg
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node[part] if isinstance(node, dict) else None
            if node is None:
                raise SystemExit(f"unknown config path: {dotted}")
        node[parts[-1]] = value
    return cfg


def cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import run

    return run(_cfg(args), supplement=args.supplement)


def cmd_prep(args: argparse.Namespace) -> int:
    from .prep import run

    return run(_cfg(args), dry_run=args.dry_run)


def cmd_dataset(args: argparse.Namespace) -> int:
    from .dataset import build

    path = build.run(_cfg(args))
    print(path)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import launch

    cfg = _cfg(args)
    if args.backend:
        cfg["train"]["backend"] = args.backend
    return launch.run(cfg, args.model)


def cmd_infer(args: argparse.Namespace) -> int:
    from .infer import run

    cfg = _cfg(args)
    if args.prompt:
        cfg["infer"]["prompt"] = args.prompt
    return run(cfg, lora=args.lora, init_image=args.init_image, audio=args.audio)


def cmd_voice(args: argparse.Namespace) -> int:
    from .voice import run

    return run(_cfg(args), mode=args.mode)


def cmd_models(args: argparse.Namespace) -> int:
    from .train import models

    for entry in models.available():
        print(f"{entry['key']:<22} {entry['family']:<10} {entry['min_vram_gb']:>5} GB  {entry.get('note', '')}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    return doctor.run(_cfg(args))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("videobox", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-c", "--config", default="config.yaml")
    p.add_argument("-s", "--set", action="append", metavar="PATH=VALUE",
                   help="override a config value, repeatable")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("ingest", help="register sources, detect model identity")
    sp.add_argument("--supplement", action="store_true",
                    help="mark sources as supplementary footage for an existing model")
    sp.set_defaults(func=cmd_ingest)

    sp = sub.add_parser("prep", help="cut, filter and normalise clips")
    sp.add_argument("--dry-run", action="store_true", help="audit only, write nothing")
    sp.set_defaults(func=cmd_prep)

    sp = sub.add_parser("dataset", help="caption, split and write the dataset")
    sp.set_defaults(func=cmd_dataset)

    sp = sub.add_parser("train", help="launch a LoRA finetune")
    sp.add_argument("--backend", choices=["local", "remote"])
    sp.add_argument("--model", default=None)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("infer", help="sample a clip from text")
    sp.add_argument("-p", "--prompt")
    sp.add_argument("--lora", default=None)
    sp.add_argument("--init-image", default=None)
    sp.add_argument("--audio", default=None)
    sp.set_defaults(func=cmd_infer)

    sp = sub.add_parser("voice", help="prepare or train the voice clone")
    sp.add_argument("--mode", choices=["prepare", "train"], default="prepare")
    sp.set_defaults(func=cmd_voice)

    sp = sub.add_parser("models", help="list supported base models")
    sp.set_defaults(func=cmd_models)

    sp = sub.add_parser("doctor", help="check the environment")
    sp.set_defaults(func=cmd_doctor)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config and not Path(args.config).exists() and Path("config.example.yaml").exists():
        if args.command not in {"models", "doctor"}:
            print("no config.yaml; copy config.example.yaml first", file=sys.stderr)
    if not shutil.which("ffmpeg"):
        print("ffmpeg not on PATH", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
