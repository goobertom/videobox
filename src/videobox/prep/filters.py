"""Per-clip quality gates and the chat filter chain."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import chat, frames
from ..media import run


def quality_reject(frames_arr: np.ndarray, cfg, duration: float) -> str | None:
    prep = cfg.get("prep") or {}
    if duration < float(prep.get("min_clip_seconds") or 0):
        return "too-short"
    if frames.blur_score(frames_arr) < float((prep.get("blur") or {}).get("min_laplacian") or 0):
        return "blurry"
    motion = frames.motion_score(frames_arr)
    motion_cfg = prep.get("motion") or {}
    if motion < float(motion_cfg.get("min") or 0):
        return "static"
    if motion > float(motion_cfg.get("max") or 1):
        return "frantic"
    return None


def chat_action(cfg, source_chat: bool, score: float) -> str:
    cfg_chat = (cfg.get("prep") or {}).get("chat") or {}
    mode = str(cfg_chat.get("mode") or "keep")
    if mode == "keep":
        return "keep"
    if not source_chat or score < float(cfg_chat.get("min_score") or 0.5):
        return "keep"
    return mode if mode in chat.MODES else "keep"


def build_chain(cfg, source: Path, facts: dict, edge: str) -> tuple[list[str], tuple[int, int]]:
    """Filter parts + (out_w, out_h). Chat handling runs before scaling."""
    width, height = facts["width"], facts["height"]
    chain: list[str] = ["[0:v]null[base]"]
    action = str((cfg.get("prep") or {}).get("chat", {}).get("mode") or "keep")
    box = chat.band_box(edge, width, height) if edge != "none" else None

    if box and action != "keep":
        scale = float((cfg.get("prep") or {}).get("chat", {}).get("blur_scale") or 0.35)
        if action == "crop":
            out_w, out_h = chat.crop_target(box, width, height)
            x, y, w, h = box
            if y > 0:
                chain.append(f"[base]crop={out_w}:{out_h}:0:0[cropped]")
            else:
                chain.append(f"[base]crop={out_w}:{out_h}:{width - out_w}:0[cropped]")
            width, height = out_w, out_h
        elif action == "blur":
            fragment = chat.filter_fragment(edge, box, scale)
            head, _, tail = fragment.partition(";")
            chain = [head] if not tail else [head, tail]
        elif action == "mask":
            chain = [chat.mask_fragment(box)]
        else:
            chain.append("[base]null[cropped]")
    else:
        chain.append("[base]null[cropped]")

    target_h = int((cfg.get("train") or {}).get("resolution") or 480) * 2
    chain.append(f"[cropped]scale=-2:{target_h}:flags=lanczos,format=yuv420p[out]")
    return chain, (width, height)


def apply(cfg, source: Path, dest: Path, facts: dict, edge: str, start: float, end: float) -> None:
    chain, _ = build_chain(cfg, source, facts, edge)
    run([
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(source),
        "-filter_complex", ";".join(chain), "-map", "[out]",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-an", str(dest),
    ])


def mask_geometry(cfg, facts: dict, edge: str) -> tuple[int, int]:
    box = chat.band_box(edge, facts["width"], facts["height"]) if edge != "none" else None
    if not box:
        return facts["width"], facts["height"]
    if str((cfg.get("prep") or {}).get("chat", {}).get("mode") or "keep") != "crop":
        return facts["width"], facts["height"]
    return chat.crop_target(box, facts["width"], facts["height"])
