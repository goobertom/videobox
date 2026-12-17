"""Dataset build: one persona, primary + supplementary footage, weighted."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from ..manifest import Manifest
from . import caption as captioner

HEADER = "file,caption,weight\n"


def _load(cfg, manifest: Manifest) -> tuple[str, list[dict]]:
    records = [
        row for row in manifest.records("prep")
        if row.get("status") == "ok" and row.get("path") and Path(row["path"]).exists()
    ]
    if not records:
        raise SystemExit("no prepared clips; run: videobox prep")

    counts: dict[str, int] = {}
    for row in records:
        counts[row.get("model") or "unknown"] = counts.get(row.get("model") or "unknown", 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)
    if len(ranked) > 1:
        print("models found: " + ", ".join(f"{name}={count}" for name, count in ranked))
        print(f"  building for {ranked[0][0]} (run again with a filter for others)")
    return ranked[0][0], [row for row in records if (row.get("model") or "unknown") == ranked[0][0]]


def run(cfg) -> Path:
    dataset = cfg.get("dataset") or {}
    manifest = Manifest(cfg.path("data") / "manifest.jsonl")
    model, records = _load(cfg, manifest)

    out_dir = cfg.resolve_dir(dataset.get("out_dir"), "data/dataset")
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    strengths = dataset.get("strength") or {}
    weights = {
        "primary": float(strengths.get("primary") or 1.0),
        "supplement": float(strengths.get("supplement") or 0.6),
    }

    rows: list[str] = []
    for index, record in enumerate(records):
        source = Path(record["path"])
        dest = clips_dir / source.name
        if not dest.exists():
            shutil.copy2(source, dest)
        base = captioner.template_caption(
            record, str((dataset.get("caption") or {}).get("template") or ""), index
        )
        text = captioner.prefix(record, base, bool(record.get("has_chat")))
        weight = weights.get(record.get("source_kind") or "primary", weights["primary"])
        rows.append(f"clips/{dest.name},\"{text}\",{weight:g}\n")

    random.Random(int((dataset.get("split") or {}).get("seed") or 0)).shuffle(rows)
    cut = max(1, int(len(rows) * float((dataset.get("split") or {}).get("val_fraction") or 0.05)))
    (out_dir / "val.csv").write_text(HEADER + "".join(rows[:cut]))
    (out_dir / "train.csv").write_text(HEADER + "".join(rows[cut:]))

    primary = sum(1 for r in records if (r.get("source_kind") or "primary") == "primary")
    supplement = len(records) - primary
    card = [
        f"# dataset: {model}\n",
        f"- clips: {len(records)} (primary {primary}, supplement {supplement})\n",
        f"- weights: primary {weights['primary']:g}, supplement {weights['supplement']:g}\n",
        f"- with chat overlay: {sum(1 for r in records if r.get('has_chat'))}\n",
        f"- voice-usable audio: {sum(1 for r in records if r.get('audio_path'))}\n",
        f"- resolution target: {(cfg.get('train') or {}).get('resolution')}\n",
    ]
    (out_dir / "README.md").write_text("".join(card))
    (out_dir / "meta.json").write_text(json.dumps({
        "model": model,
        "clips": len(records),
        "primary": primary,
        "supplement": supplement,
        "weights": weights,
    }, indent=2))

    print(f"train {len(rows) - cut}, val {cut} -> {out_dir}")
    return out_dir


def voice_samples(out_dir: Path, records: list[dict]) -> Path:
    listing = out_dir / "voice.jsonl"
    with listing.open("w") as fh:
        for record in records:
            if record.get("audio_path"):
                fh.write(json.dumps({"audio": record["audio_path"]}) + "\n")
    return listing
