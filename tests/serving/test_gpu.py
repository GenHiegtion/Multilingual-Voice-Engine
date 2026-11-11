"""Tests for CUDA OOM detection and GPU recovery."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from voice_engine.serving.gpu import GpuHealth, is_oom_error


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend CUDA is available so recovery runs its probe, without touching a real GPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: torch.ones(1))


@pytest.mark.parametrize(
    "exc,expected",
    [
        (torch.cuda.OutOfMemoryError("x"), True),
        (RuntimeError("CUDA out of memory. Tried to allocate"), True),
        (RuntimeError("CUBLAS_STATUS_ALLOC_FAILED"), True),
        (ValueError("bad"), False),
    ],
)
def test_is_oom_error_known_messages_are_detected(exc: BaseException, expected: bool) -> None:
    assert is_oom_error(exc) is expected


def test_is_oom_error_wrapped_oom_is_detected_through_cause() -> None:
    try:
        try:
            raise torch.cuda.OutOfMemoryError("inner")
        except torch.cuda.OutOfMemoryError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert is_oom_error(outer)


def test_gpu_health_recover_without_oom_does_nothing() -> None:
    gpu = GpuHealth()
    gpu.recover()
    assert not gpu.cleanup_pending and not gpu.needs_restart


@pytest.mark.usefixtures("fake_cuda")
def test_gpu_health_recover_after_oom_with_working_gpu_clears_cleanup() -> None:
    gpu = GpuHealth()
    gpu.mark_oom()
    assert gpu.cleanup_pending

    gpu.recover()
    assert not gpu.cleanup_pending and not gpu.needs_restart


@pytest.mark.usefixtures("fake_cuda")
def test_gpu_health_recover_after_oom_with_broken_gpu_needs_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_alloc(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    monkeypatch.setattr(torch, "zeros", broken_alloc)
    gpu = GpuHealth()
    gpu.mark_oom()
    gpu.recover()
    assert gpu.needs_restart
