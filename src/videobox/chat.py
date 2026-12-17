"""Locate and neutralise overlaid chat text.

Chat is a flickering, high-contrast column (usually right side) or band
(bottom). Detector: per-row / per-column temporal variance on small samples.
Handling: crop, blur or mask it — never let it into captions as content.
"""

from __future__ import annotations

import numpy as np

from .frames import row_profile

MODES = ("crop", "blur", "mask", "keep", "reject")

MIN_SHARE = 0.08
MAX_SHARE = 0.45
EDGE_SHARE = 0.55


def _edge_column(profile: np.ndarray) -> int:
    """1 when the hot zone sits toward the right edge, -1 toward the left."""
    width = len(profile)
    argmax = int(np.argmax(profile)) if width else 0
    return 1 if argmax > width / 2 else -1


def _zone(profile: np.ndarray, share: float, from_end: bool) -> tuple[int, int] | None:
    length = len(profile)
    if length < 8:
        return None
    span = max(2, int(length * share))
    values = profile[-span:] if from_end else profile[:span]
    if not values.any():
        return None
    mean = float(values.mean())
    baseline = float(np.median(profile)) or 1e-6
    if mean < baseline * 1.8:
        return None
    return (length - span, length) if from_end else (0, span)


def detect(frames: np.ndarray) -> tuple[str, float, list[float]]:
    """Return (edge, score, row_profile). Edge: right | left | bottom | none."""
    if frames.size == 0:
        return "none", 0.0, []
    height, width = frames.shape[1], frames.shape[2]
    rows = np.asarray(row_profile(frames), dtype=np.float64)
    cols = frames.var(axis=(1, 2))

    scores: dict[str, float] = {}
    bottom = _zone(rows, 0.16, from_end=True)
    if bottom:
        span = bottom[1] - bottom[0]
        scores["bottom"] = float(rows[bottom[0]:bottom[1]].mean()) * (span / max(height, 1))

    for edge, profile in (("right", cols), ("left", np.flip(cols))):
        zone = _zone(profile, 0.2, from_end=True)
        if zone:
            span = zone[1] - zone[0]
            share = span / max(width, 1)
            if MIN_SHARE <= share <= MAX_SHARE:
                scores[edge] = float(profile[zone[0]:zone[1]].mean()) * share

    if not scores:
        return "none", 0.0, rows.tolist()

    edge = max(scores, key=scores.get)
    raw = scores[edge]
    peak = max(scores.values())
    spread = peak / (sum(scores.values()) + 1e-9)
    score = min(1.0, (peak * 400.0) * (0.6 + 0.4 * spread))
    if edge in ("left", "right"):
        probed = np.flip(cols) if edge == "left" else cols
        if _edge_column(probed) < 0 and edge == "right":
            score *= 0.85
    return edge, round(score, 3), rows.tolist()


def band_box(edge: str, width: int, height: int, share: float = 0.2) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the chat zone."""
    if edge == "bottom":
        h = int(height * 0.16)
        return 0, height - h, width, h
    w = int(width * share)
    if edge == "left":
        return 0, 0, w, height
    if edge == "right":
        return width - w, 0, w, height
    return None


def crop_target(box: tuple[int, int, int, int], width: int, height: int) -> tuple[int, int]:
    x, y, w, h = box
    if y > 0:
        return width, height - h
    return width - w, height


def filter_fragment(edge: str, box: tuple[int, int, int, int], scale: float = 0.35) -> str:
    """Filter_complex fragment: input [base] -> output [out]."""
    x, y, w, h = box
    if edge in ("bottom",):
        return f"[base]drawbox=x=0:y={y}:w={w}:h={h}:color=black@{1 - scale:.2f}:t=fill[out]"
    left = max(1, int(w * scale))
    blurred = (
        f"[base]crop={w}:{h}:{x}:{y},boxblur={left}:2[blur];"
        f"[base][blur]overlay={x}:{y}[out]"
    )
    return blurred


def mask_fragment(box: tuple[int, int, int, int]) -> str:
    x, y, w, h = box
    return f"[base]drawbox=x={x}:y={y}:w={w}:h={h}:color=black@1.0:t=fill[out]"
