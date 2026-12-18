"""Persona identity keys: normalise, slug, resolve supplements onto one persona."""

from __future__ import annotations

import re
import unicodedata

SEPARATORS = re.compile(r"[\s._]+")
KEEP = re.compile(r"[^a-z0-9\-]")


def normalise(raw: str) -> str:
    text = unicodedata.normalize("NFKD", raw or "")
    text = text.encode("ascii", "ignore").decode()
    text = SEPARATORS.sub("-", text.strip().lower())
    return KEEP.sub("-", text).strip("-")


def slug(raw: str, fallback: str = "unknown") -> str:
    return normalise(raw) or fallback


def stem_slug(path_stem: str) -> str:
    """Best-effort persona from a filename: 'natalia_2024-05-01' -> 'natalia'."""
    head = re.split(r"[_ -]?\d{4}", path_stem, maxsplit=1)[0]
    return slug(head)
