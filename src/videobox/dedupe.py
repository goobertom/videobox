"""Content hashing and near-duplicate rejection."""

from __future__ import annotations

import hashlib
from pathlib import Path

HEAD_BYTES = 4 * 1024 * 1024
TAIL_BYTES = 4 * 1024 * 1024


def content_hash(path: Path) -> str:
    """Hash size + head + tail. Cheap on multi-GB files, catches re-downloads."""
    digest = hashlib.sha256()
    size = path.stat().st_size
    digest.update(str(size).encode())
    with path.open("rb") as fh:
        digest.update(fh.read(HEAD_BYTES))
        if size > HEAD_BYTES + TAIL_BYTES:
            fh.seek(-TAIL_BYTES, 2)
            digest.update(fh.read(TAIL_BYTES))
    return digest.hexdigest()


def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:32]


def distance(a: "Signature", b: "Signature") -> float:
    if not a or not b or len(a) != len(b):
        return 1.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


Signature = list[float]
