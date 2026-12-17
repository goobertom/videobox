"""Fold near-identical persona keys into one canonical key.

"Natalia_2023", "natalia-2024-05-01" and "natalia" are one person. Without
this, supplementary recordings land on a separate persona and the LoRA splits.
"""

from __future__ import annotations

import difflib

from .ingest import identity


def canonical(name: str, known: set[str], threshold: float = 0.84) -> str:
    slug = identity.normalise(name).replace(" ", "-") or "unknown"
    if slug in known:
        return slug
    best, score = slug, 0.0
    for candidate in known:
        ratio = difflib.SequenceMatcher(None, slug, candidate).ratio()
        if ratio > score:
            best, score = candidate, ratio
    return best if score >= threshold else slug


def suggest(name: str, known: set[str]) -> list[tuple[str, float]]:
    slug = identity.normalise(name).replace(" ", "-")
    scored = [
        (candidate, round(difflib.SequenceMatcher(None, slug, candidate).ratio(), 3))
        for candidate in known
    ]
    return sorted(scored, key=lambda pair: pair[1], reverse=True)[:5]
