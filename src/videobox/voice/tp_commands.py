"""External TTS engines: command templates only, no vendored code."""

from __future__ import annotations

SYNTHS = {
    "piper": "python -m piper.train --dataset {data} --out {out}",
    "xtts": "python -m TTS.bin.train_tts --dataset {data} --out {out}",
    "f5": "python train_f5.py --data {data} --ckpt {out}",
}

PREPARE = {
    "piper": "python -m piper.preprocess --dataset {data}",
    "xtts": "python -m TTS.bin.preprocess --dataset {data}",
    "f5": "python prepare_f5.py --data {data}",
}


def prepare_command(engine: str, data: str) -> str:
    return PREPARE.get(engine, "true").format(data=data)


def train_command(engine: str, data: str, out: str) -> str:
    return SYNTHS.get(engine, "true").format(data=data, out=out)


def describe() -> dict[str, str]:
    return dict(SYNTHS)
