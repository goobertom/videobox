"""Chat-overlay detection.

Captures are inconsistent: some have the chat column burnt in. A chat pane is a
rectangular band that is text-dense (high edge energy) and temporally noisy (messages
scroll) while its boundary is geometrically stable across the whole file. We score
candidate bands and return the best one if it clears the threshold.

Detection only decides; `prep` applies crop/blur/mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import frames, media

SAMPLE_FRAMES = 12
SAMPLE_WIDTH = 192
CANDIDATES = (
    ("right", 0.16), ("right", 0.20), ("right", 0.24), ("right", 0.30),
    ("left", 0.16), ("left", 0.20), ("left", 0.24),
    ("bottom", 0.14), ("bottom", 0.18), ("bottom", 0.24),
    ("top", 0.10), ("top", 0.14),
)


@dataclass
class ChatDecision:
    present: bool
    score: float
    region: list[int] | None
    side: str | None
    reason: str
    frac: float = 0.0


def _edges(frame: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(frame)
    return np.hypot(gx, gy)


def _band(shape: tuple[int, int], side: str, frac: float) -> tuple[int, int, int, int]:
    h, w = shape
    if side in ("right", "left"):
        bw = max(4, int(round(w * frac)))
        x = w - bw if side == "right" else 0
        return x, 0, bw, h
    bh = max(4, int(round(h * frac)))
    y = h - bh if side == "bottom" else 0
    return 0, y, w, bh


def _score_band(edge_map: np.ndarray, variance: np.ndarray, side: str, frac: float) -> float:
    x, y, w, h = _band(edge_map.shape, side, frac)
    edge_band = edge_map[y: y + h, x: x + w]
    var_band = variance[y: y + h, x: x + w]
    if edge_band.size == 0:
        return 0.0

    # text is high-frequency: dense strong edges
    edge_density = float((edge_band > np.percentile(edge_map, 75)).mean())
    # chat scrolls, so the band changes over time
    temporal = float(var_band.mean())
    temporal_ref = float(variance.mean()) or 1e-6
    # the band should hold most of the file's temporal activity
    hot = variance > np.percentile(variance, 90)
    confinement = float(hot[y: y + h, x: x + w].sum()) / float(hot.sum() or 1)
    # and it should be flat-ish internally, i.e. a real pane not a diagonal slice
    inside_level = float(edge_band.mean())
    outside_level = float(edge_map.mean()) or 1e-6

    return (
        0.35 * min(1.0, edge_density / 0.55)
        + 0.35 * min(1.0, temporal / temporal_ref)
        + 0.20 * min(1.0, confinement / 0.75)
        + 0.10 * min(1.0, inside_level / outside_level / 2.0)
    )


def detect(path: Path, min_score: float = 0.55) -> ChatDecision:
    try:
        info = media.probe(path)
    except media.ToolError as exc:
        return ChatDecision(False, 0.0, None, None, str(exc))

    vstream = media.video_stream(info)
    width, height = media.frame_size(info)
    if vstream is None or width < 200 or height < 200:
        return ChatDecision(False, 0.0, None, None, "no usable video stream")

    duration = media.duration_s(info)
    samples = frames.dump_gray(path, frames.sync_times(duration, SAMPLE_FRAMES), SAMPLE_WIDTH)
    if len(samples) < 4:
        return ChatDecision(False, 0.0, None, None, "not enough decodable frames")

    variance = frames.temporal_variance(samples)
    edge_map = np.mean([_edges(f) for f in samples], axis=0)

    best = ChatDecision(False, 0.0, None, None, "below threshold")
    for side, frac in CANDIDATES:
        score = _score_band(edge_map, variance, side, frac)
        if score > best.score:
            best = ChatDecision(False, score, None, side, "candidate", frac)

    if best.score < min_score or best.side is None:
        best.reason = f"no band cleared {min_score:.2f}"
        return best

    x, y, w, h = _band((height, width), best.side, best.frac)
    return ChatDecision(True, best.score, [x, y, w, h], best.side, "detected", best.frac)


def clamp_region(region: list[int], width: int, height: int) -> list[int]:
    x, y, w, h = region
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return [x, y, w, h]


def pad_region(region: list[int], pad: int, width: int, height: int) -> list[int]:
    x, y, w, h = region
    return clamp_region([x - pad, y - pad, w + 2 * pad, h + 2 * pad], width, height)


def crop_target(region: list[int] | None, width: int, height: int) -> tuple[int, int] | None:
    """Output size after a crop, or None when the band spans a full axis."""
    if not region:
        return None
    x, y, w, h = region
    if w >= width:
        return (width, max(2, height - h))
    if h >= height:
        return (max(2, width - w), height)
    return None
