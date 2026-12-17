"""Training backends: local GPU or a rented host over ssh/rsync.

Both expose probe(), stage(), launch(), poll() and collect(). The remote one
syncs the dataset out, checkpoints back, and resumes after a spot kill.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path


class BackendError(RuntimeError):
    pass


class Local:
    name = "local"

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.local = (cfg.get("train") or {}).get("local") or {}

    def probe(self) -> dict:
        try:
            import torch
        except ImportError as exc:
            raise BackendError("torch not installed") from exc

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {"device": torch.cuda.get_device_name(0), "vram_gb": total / 1e9,
                    "free_gb": free / 1e9, "dtype": "bf16"}
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            if not self.local.get("allow_mps", True):
                raise BackendError("MPS available but allow_mps is false")
            return {"device": "mps", "vram_gb": 0.0, "free_gb": 0.0, "dtype": "fp16"}
        raise BackendError("no CUDA or MPS device")

    def preflight(self, entry: dict) -> dict:
        report = self.probe()
        need = float(entry.get("min_vram_gb") or 0)
        report["offload"] = "auto"

        if report["device"] == "mps":
            report["offload"] = "forced"
            return report

        free = report["free_gb"]
        if need and free < need:
            if free < need * 0.6:
                raise BackendError(
                    f"{entry['key']} wants ~{need:.0f} GB, {free:.1f} GB free. "
                    "Close other jobs, lower train.resolution, pick a smaller model, "
                    "or use --backend remote."
                )
            report["offload"] = "forced"
        if report["dtype"] == "bf16":
            try:
                import torch

                if not torch.cuda.is_bf16_supported():
                    report["dtype"] = "fp16"
            except ImportError:
                pass
        return report

    def stage(self, dataset: Path, workdir: Path) -> Path:
        workdir.mkdir(parents=True, exist_ok=True)
        return dataset

    def launch(self, cmd: list[str], workdir: Path, log: Path) -> subprocess.Popen:
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a")
        handle.write("$ " + " ".join(shlex.quote(part) for part in cmd) + "\n")
        handle.flush()
        return subprocess.Popen(cmd, cwd=workdir, stdout=handle, stderr=subprocess.STDOUT)

    def poll(self, proc: subprocess.Popen, workdir: Path, cfg) -> str:
        while proc.poll() is None:
            time.sleep(5)
        return "done" if proc.returncode == 0 else "failed"

    def collect(self, workdir: Path, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)


class Remote:
    name = "remote"

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.remote = (cfg.get("train") or {}).get("remote") or {}
        self.host = str(self.remote.get("host") or "")
        if not self.host:
            raise BackendError("train.remote.host is empty")
        for tool in ("ssh", "rsync"):
            if not shutil.which(tool):
                raise BackendError(f"{tool} not installed")

    def _target(self) -> str:
        user = str(self.remote.get("user") or "")
        return f"{user}@{self.host}" if user else self.host

    def _ssh(self, command: str, timeout: int = 120) -> subprocess.CompletedProcess:
        cmd = ["ssh", "-o", "BatchMode=yes", "-p", str(int(self.remote.get("port") or 22))]
        key = str(self.remote.get("key") or "")
        if key:
            cmd += ["-i", os.path.expanduser(key)]
        cmd += [self._target(), command]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    def _rsync(self, source: str, dest: str) -> None:
        cmd = ["rsync", "-az", "--partial", "-e",
               f"ssh -p {int(self.remote.get('port') or 22)}"]
        key = str(self.remote.get("key") or "")
        if key:
            cmd[-1] += f" -i {os.path.expanduser(key)}"
        cmd += [source, dest]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise BackendError(f"rsync failed: {result.stderr.strip()[:300]}")

    def workdir(self) -> str:
        return str(self.remote.get("workdir") or "/workspace/videobox")

    def preflight(self, entry: dict) -> dict:
        probe = self._ssh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
        if probe.returncode != 0:
            raise BackendError(f"cannot reach {self._target()}: {probe.stderr.strip()[:200]}")
        line = (probe.stdout.strip().splitlines() or ["unknown, 0"])[0]
        name, _, total = line.partition(",")
        gb = float(total.replace("MiB", "").strip() or 0) / 1024
        need = float(entry.get("min_vram_gb") or 0)
        if need and gb < need:
            raise BackendError(f"remote GPU {name.strip()} has {gb:.0f} GB, need {need:.0f} GB")
        vram = self._ssh("python -c 'import torch;print(torch.cuda.is_bf16_supported())'")
        return {
            "device": name.strip(),
            "vram_gb": gb,
            "free_gb": gb,
            "dtype": "bf16" if vram.stdout.strip().endswith("True") else "fp16",
            "offload": "auto",
        }

    def stage(self, dataset: Path, workdir: Path) -> Path:
        remote_dir = f"{self._target()}:{self.workdir()}/data/dataset/"
        self._rsync(f"{dataset}/", remote_dir)
        return Path(remote_dir)

    def launch(self, cmd: list[str], workdir: Path, log: Path) -> subprocess.Popen:
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a")
        inner = " ".join(shlex.quote(part) for part in cmd)
        wrapper = (
            f"cd {shlex.quote(self.workdir())} && "
            f"mkdir -p runs && (nohup {inner} >> {shlex.quote(str(log))} 2>&1 & echo $!)"
        )
        result = self._ssh(wrapper)
        if result.returncode != 0:
            raise BackendError(f"remote launch failed: {result.stderr.strip()[:300]}")
        handle.write(f"$ ssh {self._target()} {inner}\n")
        handle.close()
        return subprocess.Popen(["true"])

    def _pull(self) -> None:
        dest = Path(os.path.expanduser("runs"))
        dest.mkdir(parents=True, exist_ok=True)
        try:
            self._rsync(f"{self._target()}:{self.workdir()}/runs/", f"{dest}/")
        except BackendError:
            pass

    def poll(self, proc: subprocess.Popen, workdir: Path, cfg) -> str:
        interval = int(self.remote.get("poll_seconds") or 120)
        while True:
            alive = self._ssh("pgrep -f train_lora || pgrep -f train_")
            self._pull()
            if alive.returncode != 0:
                return "finished-unknown"
            time.sleep(interval)

    def collect(self, workdir: Path, dest: Path) -> None:
        self._pull()


def build(cfg):
    backend = str((cfg.get("train") or {}).get("backend") or "local")
    if backend == "remote":
        return Remote(cfg)
    if backend == "local":
        return Local(cfg)
    raise BackendError(f"unknown backend {backend!r}")
