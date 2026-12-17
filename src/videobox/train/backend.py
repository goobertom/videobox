"""Execution backends: local GPU, or a machine you already have over ssh.

Both implement the same interface so `launch` never branches on the target. Credentials
and host come from the environment, nothing is committed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from abc import ABC, abstractmethod
from pathlib import Path

from ..config import Config
from ..manifest import Manifest
from .models import ModelSpec

ENV_REMOTE = "VIDEOBOX_REMOTE"
ENV_REMOTE_DIR = "VIDEOBOX_REMOTE_DIR"


class BackendError(RuntimeError):
    pass


def _which(binary: str) -> str | None:
    return shutil.which(binary)


def gpu_report() -> tuple[str, float]:
    """(device, vram_gb). Falls back to ('cpu', 0)."""
    if _which("nvidia-smi"):
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first = proc.stdout.strip().splitlines()[0]
            try:
                return "cuda", float(first) / 1024.0
            except ValueError:
                pass
    try:
        import torch  # noqa: PLC0415

        if torch.backends.mps.is_available():
            return "mps", 0.0
    except Exception:  # noqa: BLE001
        pass
    return "cpu", 0.0


class Backend(ABC):
    name = "abstract"

    @abstractmethod
    def preflight(self, spec: ModelSpec, cfg: Config) -> list[str]:
        """Validate, returning warnings. Raise BackendError when unusable."""

    @abstractmethod
    def run(self, cmd: list[str], cwd: Path, log: Path, output_dir: Path) -> int:
        """Run to completion, returning the exit code. Must survive interrupts."""

    def finish(self, output_dir: Path) -> None:
        """Called after the run, success or not."""


class LocalBackend(Backend):
    name = "local"

    def __init__(self) -> None:
        self.device = "cpu"
        self.vram_gb = 0.0

    def preflight(self, spec: ModelSpec, cfg: Config) -> list[str]:
        warnings: list[str] = []
        self.device, self.vram_gb = gpu_report()

        if cfg.train.device != "auto":
            self.device = cfg.train.device
        if self.device == "cpu":
            warnings.append("no GPU detected; a LoRA run will be extremely slow")
        if self.device == "mps":
            warnings.append("MPS: bf16 is emulated here, expect fp32-ish memory use")

        if spec.vram_gb and self.vram_gb and self.vram_gb < spec.vram_gb:
            if cfg.train.offload == "auto":
                warnings.append(
                    f"need ~{spec.vram_gb:.0f} GB, have {self.vram_gb:.0f} GB — "
                    "enabling sequential offload and halving clip length"
                )
                os.environ["VIDEOBOX_FORCE_OFFLOAD"] = "sequential"
            else:
                warnings.append(
                    f"need ~{spec.vram_gb:.0f} GB, have {self.vram_gb:.0f} GB "
                    f"(offload={cfg.train.offload})"
                )
        return warnings

    def env(self, cfg: Config) -> dict[str, str]:
        env = dict(os.environ)
        env["VIDEOBOX_DEVICE"] = self.device
        env["VIDEOBOX_MIXED_PRECISION"] = (
            "fp16" if self.device == "mps" and cfg.train.mixed_precision == "bf16"
            else cfg.train.mixed_precision
        )
        env["VIDEOBOX_OFFLOAD"] = env.get("VIDEOBOX_FORCE_OFFLOAD", cfg.train.offload)
        return env

    def run(self, cmd: list[str], cwd: Path, log: Path, output_dir: Path) -> int:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(cmd)}\n")
            fh.flush()
            proc = subprocess.Popen(
                cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT,
                env={**self.env(self._cfg)} if hasattr(self, "_cfg") else None,
            )
            try:
                return proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return 130


class RemoteBackend(Backend):
    name = "remote"

    def __init__(self, manifest: Manifest | None = None) -> None:
        self.host = os.environ.get(ENV_REMOTE, "")
        self.dir = os.environ.get(ENV_REMOTE_DIR, "")
        self.manifest = manifest
        self._stop = threading.Event()

    def _ssh(self, command: str, timeout: int | None = None) -> subprocess.CompletedProcess:
        if not self.host:
            raise BackendError(f"{ENV_REMOTE} is not set (e.g. user@host)")
        return subprocess.run(
            ["ssh", "-o", "BatchMode=yes", self.host, command],
            capture_output=True, text=True, timeout=timeout, check=False,
        )

    def preflight(self, spec: ModelSpec, cfg: Config) -> list[str]:
        if not self.host:
            raise BackendError(f"{ENV_REMOTE} is not set (e.g. user@host)")
        if not self.dir:
            raise BackendError(f"{ENV_REMOTE_DIR} is not set (remote working directory)")
        if not _which("rsync"):
            raise BackendError("rsync is required for the remote backend")

        probe = self._ssh("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits", timeout=30)
        if probe.returncode != 0:
            raise BackendError(f"remote GPU check failed: {probe.stderr.strip()}")
        try:
            vram = float(probe.stdout.strip().splitlines()[0]) / 1024.0
        except (ValueError, IndexError):
            raise BackendError("could not read remote VRAM") from None

        warnings = []
        if spec.vram_gb and vram < spec.vram_gb:
            warnings.append(f"remote has {vram:.0f} GB, model wants ~{spec.vram_gb:.0f} GB")
        return warnings

    def push(self, cfg: Config) -> None:
        self._ssh(f"mkdir -p {self.dir}/dataset")
        media_dirs = [cfg.paths.dataset]
        for local in media_dirs:
            subprocess.run(
                ["rsync", "-az", "--delete", f"{local}/", f"{self.host}:{self.dir}/dataset/"],
                check=False,
            )

    def pull(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-az", f"{self.host}:{self.dir}/output/", f"{output_dir}/"],
            check=False,
        )

    def _watch(self, output_dir: Path, interval: int) -> None:
        while not self._stop.wait(interval):
            self.pull(output_dir)

    def run(self, cmd: list[str], cwd: Path, log: Path, output_dir: Path) -> int:
        self.push(self._cfg)
        log.parent.mkdir(parents=True, exist_ok=True)

        resume = self.resume_args(output_dir)
        remote_cmd = "cd {} && {}".format(self.dir, " ".join([*cmd, *resume]))

        watcher = threading.Thread(target=self._watch, args=(output_dir, 120), daemon=True)
        watcher.start()
        try:
            proc = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", self.host, remote_cmd],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"$ ssh {self.host} {remote_cmd}\n")
                assert proc.stdout is not None
                for line in proc.stdout:
                    fh.write(line)
                return proc.wait()
        finally:
            self._stop.set()
            self.pull(output_dir)
            if self.manifest:
                self.manifest.append({"stage": "train", "kind": "remote_run",
                                      "host": self.host, "dir": self.dir})

    def resume_args(self, output_dir: Path) -> list[str]:
        if any(output_dir.glob("checkpoint-*")) or any(output_dir.glob("*.safetensors")):
            return ["--resume"]
        return []


def build(name: str, cfg: Config, manifest: Manifest | None = None) -> Backend:
    backend: Backend
    if name == "local":
        backend = LocalBackend()
    elif name == "remote":
        backend = RemoteBackend(manifest)
    else:
        raise BackendError(f"unknown backend {name!r}")
    backend._cfg = cfg  # type: ignore[attr-defined]
    return backend
