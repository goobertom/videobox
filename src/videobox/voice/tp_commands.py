"""Concrete clone-trainer command lines. Swap freely."""

from __future__ import annotations

from pathlib import Path


class UnknownTrainer(RuntimeError):
    pass


def _xtts(dataset: Path, output: Path) -> list[str]:
    # Coqui XTTS v2 finetune recipe
    return [
        "python", "-m", "TTS.bin.train_xtts",
        "--config_path", "recipes/ljspeech/xtts_v2/train_xtts_v2_ljspeech.yml",
        "--dataset_path", str(dataset),
        "--output_path", str(output),
        "--restore_path", "tts_models/multilingual/multi-dataset/xtts_v2",
    ]


def _xtts_synth(model_dir: Path, text: str, out: Path) -> list[str]:
    return ["tts", "--model_path", str(model_dir), "--text", text, "--out_path", str(out)]


def _rvc(dataset: Path, output: Path) -> list[str]:
    # Retrieval-based Voice Conversion: preprocess + extract + train
    return [
        "python", "infer/modules/train/preprocess.py", str(dataset), "40000", "8", str(output),
    ]


def _rvc_synth(model_dir: Path, text: str, out: Path) -> list[str]:
    return ["python", "infer/modules/tts/tts.py", "--text", text, "--model", str(model_dir), "--out", str(out)]


TRAINERS = {"xtts-v2": _xtts, "rvc": _rvc}
SYNTHS = {"xtts-v2": _xtts_synth, "rvc": _rvc_synth}
