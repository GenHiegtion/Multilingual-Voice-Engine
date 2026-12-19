"""CUDA out-of-memory detection and recovery between requests."""

from __future__ import annotations

import gc
import logging
import sys

log = logging.getLogger(__name__)

_OOM_MARKERS = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED")


def is_oom_error(exc: BaseException) -> bool:
    """Return True if ``exc`` or any exception in its cause/context chain is a CUDA OOM."""
    torch = sys.modules.get("torch")
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if torch is not None and isinstance(cur, torch.cuda.OutOfMemoryError):
            return True
        if isinstance(cur, RuntimeError) and any(m in str(cur) for m in _OOM_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


class GpuHealth:
    """Tracks an OOM and frees GPU memory before the next request.

    Cleanup runs at the start of the next request rather than inside the failing one, because
    the failing request's frames still hold its allocations until it has fully unwound.
    """

    def __init__(self) -> None:
        self._cleanup_pending = False
        self._unhealthy = False

    @property
    def cleanup_pending(self) -> bool:
        """True after an OOM until the next ``recover`` call."""
        return self._cleanup_pending

    @property
    def needs_restart(self) -> bool:
        """True once the GPU failed a probe after cleanup; the process should be replaced."""
        return self._unhealthy

    def mark_oom(self) -> None:
        """Record that a request ran out of GPU memory."""
        self._cleanup_pending = True

    def recover(self) -> None:
        """Free cached memory after an OOM and probe the GPU, if an OOM was recorded.

        Without PyTorch (the audio.cpp runtime) there is no allocator to empty or probe, so the
        process is reported unhealthy and gets replaced.
        """
        if not self._cleanup_pending:
            return
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is None:
            log.error("Out of GPU memory without PyTorch to recover; process needs a restart")
            self._unhealthy = True
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
            self._probe()
        self._cleanup_pending = False

    def _probe(self) -> None:
        import torch

        try:
            torch.zeros(1, device="cuda").add_(1)
            torch.cuda.synchronize()
        except RuntimeError:
            log.error("GPU probe allocation failed after OOM cleanup; process needs a restart", exc_info=True)
            self._unhealthy = True
