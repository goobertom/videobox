"""Manifest: append-only JSONL record of every unit of work.

Stages consult it to stay idempotent and resumable, and it carries the chat-overlay
decision so `prep` applies exactly what `ingest` (or you) concluded.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Iterator

KIND_SOURCE = "source"
KIND_REJECT = "reject"
KIND_NORMALIZED = "normalized"
KIND_CLIP = "clip"
KIND_AUDIO = "audio"

STAGE_INGEST = "ingest"
STAGE_PREP = "prep"
STAGE_VOICE = "voice"


class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        record = dict(record)
        record.setdefault("ts", time.time())
        line = json.dumps(record, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return record

    def records(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def of_kind(self, kind: str, stage: str | None = None) -> list[dict[str, Any]]:
        return [
            r for r in self.records()
            if r.get("kind") == kind and (stage is None or r.get("stage") == stage)
        ]

    def hashes(self, stage: str) -> set[str]:
        return {r["hash"] for r in self.of_kind(KIND_SOURCE, stage) if r.get("hash")}

    def rejected(self, stage: str) -> dict[str, str]:
        return {r["hash"]: r.get("reason", "") for r in self.of_kind(KIND_REJECT, stage) if r.get("hash")}

    def clip_hashes(self) -> set[str]:
        return {r["hash"] for r in self.of_kind(KIND_CLIP, STAGE_PREP) if r.get("hash")}

    def done_paths(self, kind: str, stage: str) -> set[str]:
        return {r["path"] for r in self.of_kind(kind, stage) if r.get("path")}
