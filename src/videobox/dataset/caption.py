"""Captioning. Template captions work out of the box; VLM captions are better."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..config import Config

FRAMINGS = [
    "webcam medium shot",
    "close-up webcam framing",
    "static tripod shot",
    "slightly high angle webcam shot",
]
SETTINGS = ["bedroom", "living room", "home studio", "dim room with warm lamp light"]
MOTION = [
    "she moves slowly and looks at the camera",
    "she shifts her weight and smiles",
    "she talks to the camera and gestures",
]


def _pick(options: list[str], key: str) -> str:
    digest = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return options[digest % len(options)]


def template(clip: Path, record: dict) -> str:
    key = clip.stem
    parts = [
        _pick(SETTINGS, key),
        _pick(FRAMINGS, key + "f"),
        _pick(MOTION, key + "m"),
    ]
    if record.get("chat_present") and record.get("chat_action") == "keep":
        parts.append("on-screen chat overlay")
    parts.append("single person, natural light, sharp focus")
    return ", ".join(parts)


def vlm(clip: Path, cfg: Config) -> str:
    """Caption with a local HF vision model. Falls back to template on any problem."""
    from .. import frames, media

    try:
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
    except ImportError:
        return ""

    model_id = cfg.dataset.vlm_model
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )

    duration = media.duration_s(media.probe(clip))
    times = frames.sync_times(duration, cfg.dataset.frames_per_clip)
    tmp = clip.parent / "_frames"
    tmp.mkdir(exist_ok=True)
    images = []
    for index, t in enumerate(times):
        dest = tmp / f"{clip.stem}_{index}.jpg"
        if not dest.exists():
            media.run([
                media.ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{t:.3f}",
                "-i", str(clip), "-frames:v", "1", "-vf", "scale=448:-2", str(dest),
            ])
        images.append(dest)

    if not images:
        return ""

    content = [{"type": "image", "url": str(p)} for p in images]
    content.append({
        "type": "text",
        "text": "Describe this webcam video clip in one comma-separated caption: "
                "setting, framing, subject, action, lighting. No names, no chat text.",
    })
    try:
        inputs = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=64)
        text = processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return " ".join(text.split())
    except Exception:  # noqa: BLE001 - captioning must never kill a build
        return ""
    finally:
        for path in images:
            path.unlink(missing_ok=True)


def make(clip: Path, record: dict, cfg: Config) -> str:
    if cfg.dataset.captioner == "vlm":
        caption = vlm(clip, cfg)
        if caption:
            return caption
    return template(clip, record)
