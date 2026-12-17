"""Append-only JSONL manifest of everything ingested and prepared."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

FIELDS = (
    "path",
    "kind",
    "stage",
    "status",
    "source",
    "source_kind",
    "model",
    "identity_mode",
    "identity_score",
    "chat_band",
    "has_chat",
    "music",
    "music_score",
    "duration",
    "width",
    "height",
    "bitrate_kbps",
    "fps",
    "sha",
    "start",
    "end",
    "rms",
    "audio_path",
    "notes",
)


class Manifest:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: dict[str, Any]) -> None:
        row = {field: record.get(field) for field in FIELDS}
        row["notes"] = row.get("notes") or ""
        with self.path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")

    def records(self, stage: str | None = None) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return iter(())
        return self._read(stage)

    def _read(self, stage: str | None) -> Iterator[dict[str, Any]]:
        with self.path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if stage and row.get("stage") != stage:
                    continue
                yield row

    def known_hashes(self) -> set[str]:
        return {row["sha"] for row in self.records("ingest") if row.get("sha")}

    def known_paths(self, stage: str) -> set[str]:
        return {os.path.realpath(row["path"]) for row in self.records(stage) if row.get("path")}

    def models(self) -> set[str]:
        return {
            row["model"]
            for row in self.records("ingest")
            if row.get("status") == "ok" and row.get("model")
        }

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for row in self.records():
            key = f"{row.get('stage')}/{row.get('status')}"
            out[key] = out.get(key, 0) + 1
        return out
