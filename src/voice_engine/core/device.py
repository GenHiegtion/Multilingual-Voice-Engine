"""Device detection, optimization settings, and inference execution."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from voice_engine.core.exceptions import MPSRuntimeError

log = logging.getLogger("voice_engine.core.device")


def _warn_if_unavailable(device: str) -> None:
    """Log a warning if the requested hardware device is not available."""
    import torch

    dev = device.lower()
    if dev == "mps" and not torch.backends.mps.is_available():
        log.warning("MPS device requested, but torch.backends.mps.is_available() is False.")
    elif dev.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA device requested, but torch.cuda.is_available() is False.")


def resolve_device(device: str = "auto") -> str:
    """Resolve compute device with priority: CUDA -> MPS -> CPU.

    When device is 'auto':
      1. torch.cuda.is_available()         -> 'cuda'
      2. torch.backends.mps.is_available() -> 'mps'
      3. fallback                          -> 'cpu'
    When explicitly specified: log warning if unavailable, return specified device.
    """
    if device != "auto":
        _warn_if_unavailable(device)
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_optimize(device: str) -> bool:
    """Determine whether torch.compile (optimize=True) is safe to enable.

    torch.compile is only stable and recommended on CUDA.
    On MPS and CPU, optimize MUST be False to prevent crashes and slowdowns.
    """
    return device.lower().startswith("cuda")


def safe_inference(fn: Callable[..., Any], *args: Any, primary_device: str, **kwargs: Any) -> Any:
    """Execute inference callable with fail-fast MPS error wrapping.

    If an MPS-related RuntimeError or NotImplementedError occurs on MPS,
    wrap and raise MPSRuntimeError immediately with diagnostic info.
    Does NOT automatically fallback to CPU to avoid double memory allocation.
    """
    try:
        return fn(*args, **kwargs)
    except (RuntimeError, NotImplementedError) as exc:
        if primary_device.lower() == "mps" and "mps" in str(exc).lower():
            log.error("MPS runtime error during inference: %s", exc, exc_info=True)
            raise MPSRuntimeError(f"MPS runtime error during inference: {exc}") from exc
        raise
