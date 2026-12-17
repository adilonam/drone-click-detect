"""Detect CPU / RAM / GPU and say which SAM2 model size should run on this machine.

The thresholds below are rules of thumb (weights size + working memory), not measured
benchmarks. Use the real step time shown after a tracking run for actual speed.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass

GB = 1024**3

# name -> (params in millions, weights MB, min free RAM GB on CPU, min free VRAM GB on GPU)
SAM2_MODELS: dict[str, tuple[float, int, float, float]] = {
    "sam2.1_t.pt": (38.9, 156, 3.0, 2.0),
    "sam2.1_s.pt": (46.0, 184, 4.0, 2.5),
    "sam2.1_b.pt": (80.8, 309, 5.0, 3.5),
    "sam2.1_l.pt": (224.4, 898, 8.0, 6.0),
}


@dataclass
class HardwareInfo:
    cpu_name: str
    cpu_cores: int
    ram_total_gb: float
    ram_free_gb: float
    gpu_name: str | None
    vram_total_gb: float
    vram_free_gb: float
    device: str  # "cuda" | "mps" | "cpu"
    cuda_issue: str | None = None  # why a CUDA build of torch could not use the GPU


def _ram_bytes() -> tuple[int, int]:
    """(total, available) system memory in bytes."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except ImportError:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, val = line.split(":", 1)
                info[key] = int(val.split()[0]) * 1024
        return info["MemTotal"], info.get("MemAvailable", info["MemFree"])


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def detect() -> HardwareInfo:
    import warnings

    import torch

    total, free = _ram_bytes()
    gpu_name, vram_total, vram_free, device, cuda_issue = None, 0.0, 0.0, "cpu", None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cuda_ok = torch.cuda.is_available()
    if not cuda_ok and torch.version.cuda:
        reason = next((str(w.message).split("\n")[0] for w in caught if "CUDA" in str(w.message)), "")
        cuda_issue = (
            f"torch {torch.__version__} is built for CUDA {torch.version.cuda} but cannot use the GPU. "
            f"{reason}"
        ).strip()
    elif not cuda_ok:
        cuda_issue = "This torch build has no CUDA support (CPU-only wheel)."
    if cuda_ok:
        device = "cuda"
        gpu_name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        vram_total, vram_free = total_b / GB, free_b / GB
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device, gpu_name = "mps", "Apple GPU (shares system RAM)"
    return HardwareInfo(
        cpu_name=_cpu_name(),
        cpu_cores=os.cpu_count() or 1,
        ram_total_gb=total / GB,
        ram_free_gb=free / GB,
        gpu_name=gpu_name,
        vram_total_gb=vram_total,
        vram_free_gb=vram_free,
        device=device,
        cuda_issue=cuda_issue,
    )


def assess(hw: HardwareInfo, device: str) -> list[dict]:
    """One row per SAM2 model: does it fit in the memory of `device` ("cuda", "mps" or "cpu")?

    `device` is the device the tracker will really use, so the verdict matches what runs.
    """
    use_vram = device == "cuda"
    free = hw.vram_free_gb if use_vram else hw.ram_free_gb
    rows = []
    for name, (params, weights_mb, need_ram, need_vram) in SAM2_MODELS.items():
        need = need_vram if use_vram else need_ram
        rows.append(
            {
                "model": name,
                "params (M)": params,
                "weights (MB)": weights_mb,
                "needs RAM (GB)": need_ram,
                "needs VRAM (GB)": need_vram,
                f"fits on {device.upper()}": "yes" if free >= need else "no",
                "works": free >= need,
            }
        )
    return rows


def recommend(rows: list[dict]) -> str | None:
    """Largest model that fits; None if even the smallest does not."""
    fitting = [r["model"] for r in rows if r["works"]]
    return fitting[-1] if fitting else None
