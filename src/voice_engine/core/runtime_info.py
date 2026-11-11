"""Hardware and software facts that can change the numbers a synthesis produces.

The same seed and input can sound different on another GPU, driver, library version or
compile state. These facts are logged once at model load and attached to every request's
metrics, so two outputs can be compared knowing what each ran on.
"""

from __future__ import annotations

import contextlib
import logging
import subprocess
from importlib import metadata
from typing import Any

import torch

log = logging.getLogger("voice_engine.core.runtime_info")

NVIDIA_SMI_TIMEOUT_SECONDS = 5.0


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _nvidia_driver_version() -> str | None:
    """Return the NVIDIA driver version reported by nvidia-smi, or None if unavailable."""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            check=True,
        )
        lines = proc.stdout.strip().splitlines()
        return lines[0].strip() if lines else None
    return None


def _cuda_info(device: str) -> dict[str, Any]:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return {}
    index = torch.device(device).index or 0
    props = torch.cuda.get_device_properties(index)
    return {
        "gpu_name": props.name,
        "gpu_compute_capability": f"{props.major}.{props.minor}",
        "gpu_memory_gb": round(props.total_memory / 1024**3, 1),
        "nvidia_driver": _nvidia_driver_version(),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
    }


def compile_active(tts_model: Any) -> bool | None:
    """Return whether VoxCPM's torch.compile wrappers are in place.

    VoxCPM catches compile failures, prints a warning to stderr and continues uncompiled, so
    the requested ``optimize`` flag alone does not say what actually runs. Compiled modules
    expose ``_orig_mod``. Returns None when the model does not have the expected layout.
    """
    try:
        modules = (tts_model.feat_encoder, tts_model.feat_decoder.estimator)
    except AttributeError:
        return None
    return all(hasattr(module, "_orig_mod") for module in modules)


def collect_runtime_info(device: str, optimize_requested: bool, tts_model: Any = None) -> dict[str, Any]:
    """Describe the device, library versions and compile state the engine runs with."""
    return {
        "device": device,
        **_cuda_info(device),
        "torch": torch.__version__,
        "voxcpm": _package_version("voxcpm"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "compile_requested": optimize_requested,
        "compile_active": compile_active(tts_model) if optimize_requested else False,
    }
