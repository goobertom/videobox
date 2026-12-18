"""Suggest merges between persona keys: one model under several folder names."""

from __future__ import annotations

import difflib

from .ingest import identity


def suggest(name: str, known: set[str], limit: int = 5) -> list[tuple[str, float]]:
    slug = identity.slug(name)
    scored = [
        (candidate, round(difflib.SequenceMatcher(None, slug, candidate).ratio(), 3))
        for candidate in known
    ]
    return sorted(scored, key=lambda pair: pair[1], reverse=True)[:limit]


def canonical(name: str, known: set[str], threshold: float = 0.84) -> str:
    """Map a variant onto an existing key when it is close enough, else keep it."""
    slug = identity.slug(name)
    if slug in known:
        return slug
    for candidate, ratio in suggest(name, known):
        if ratio >= threshold:
            return candidate
    return slug


def report(pairs: list[tuple[str, set[str]]], threshold: float = 0.84) -> list[str]:
    lines: list[str] = []
    for name, known in pairs:
        for candidate, ratio in suggest(name, known - {identity.slug(name)}):
            if ratio >= threshold:
                lines.append(f"{name} ~ {candidate} ({ratio})")
    return lines
