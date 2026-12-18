"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config as config_mod
from .config import Config, ConfigError
from .train import models


def _cfg(args: argparse.Namespace) -> Config:
    return config_mod.load(getattr(args, "config", None))


def cmd_ingest(args: argparse.Namespace) -> int:
    from . import ingest

    cfg = _cfg(args)
    if args.cleanup:
        print(f"removed {ingest.cleanup_raw(cfg)} source copies")
        return 0
    if not args.from_dir and not args.url_list:
        print("need --from-dir or --url-list", file=sys.stderr)
        return 2
    count = ingest.run(
        Path(args.from_dir) if args.from_dir else None,
        Path(args.url_list) if args.url_list else cfg.paths.urls,
        cfg,
    )
    print(f"ingested {count} new source(s)")
    return 0


def cmd_prep(args: argparse.Namespace) -> int:
    from . import prep

    cfg = _cfg(args)
    count = prep.run(cfg, dry_run=args.dry_run)
    print(("would process" if args.dry_run else "wrote") + f" {count} source(s)")
    if not args.dry_run:
        print(f"audit: {prep.audit_path(cfg)}")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    from .dataset import build as dataset_build

    path = dataset_build.run(_cfg(args))
    print(f"dataset written to {path.parent}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .train import launch

    cfg = _cfg(args)
    if args.backend:
        cfg.train.backend = args.backend
    return launch.run(cfg, args.model)


def cmd_infer(args: argparse.Namespace) -> int:
    from . import infer

    cfg = _cfg(args)
    out = infer.run(
        cfg, args.prompt, args.model,
        Path(args.out) if args.out else None,
        Path(args.audio) if args.audio else None,
    )
    print(f"wrote {out}")
    return 0


def cmd_voice(args: argparse.Namespace) -> int:
    from . import voice

    cfg = _cfg(args)
    if args.action == "prep":
        print(f"kept {voice.prep(cfg)} speech segment(s)")
    elif args.action == "train":
        return voice.train(cfg, args.model)
    else:
        print(f"wrote {voice.speak(cfg, args.text, args.model)}")
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    for key, spec in sorted(models.load().items()):
        print(f"{key:20} {spec.vram_gb:>4.0f} GB  {spec.label}")
        if spec.notes:
            print(f"{'':20} {spec.notes}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="videobox", description=__doc__)
    parser.add_argument("--config", help="config file (default: config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="register sources, dedupe, normalise, extract audio")
    p.add_argument("--from-dir")
    p.add_argument("--url-list")
    p.add_argument("--cleanup", action="store_true", help="delete already-normalised sources")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("prep", help="cut and filter training clips")
    p.add_argument("--dry-run", action="store_true", help="only show chat decisions")
    p.set_defaults(func=cmd_prep)

    p = sub.add_parser("dataset", help="caption, split, write metadata")
    p.set_defaults(func=cmd_dataset)

    p = sub.add_parser("train", help="run a LoRA finetune")
    p.add_argument("--backend", choices=["local", "remote"])
    p.add_argument("--model")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("infer", help="generate a clip from a prompt")
    p.add_argument("--prompt", required=True)
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--audio", help="audio take to mux in (lipsync)")
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser("voice", help="voice-clone stages")
    p.add_argument("action", choices=["prep", "train", "speak"])
    p.add_argument("--model", default="xtts-v2")
    p.add_argument("--text", default="")
    p.set_defaults(func=cmd_voice)

    p = sub.add_parser("models", help="list base models and their cost")
    p.set_defaults(func=cmd_models)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"config: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - keep the CLI honest
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
