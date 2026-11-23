"""Tests for the runtime facts recorded at model load and attached to request metrics."""

from __future__ import annotations

import logging
import subprocess
from types import SimpleNamespace
from typing import Any

import pytest

from voice_engine.core import runtime_info
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.runtime_info import collect_runtime_info, compile_active


def _tts_model(compiled: bool) -> SimpleNamespace:
    def module() -> SimpleNamespace:
        return SimpleNamespace(_orig_mod=object()) if compiled else SimpleNamespace()

    return SimpleNamespace(feat_encoder=module(), feat_decoder=SimpleNamespace(estimator=module()))


def test_compile_active_detects_compiled_and_uncompiled_modules() -> None:
    assert compile_active(_tts_model(compiled=True)) is True
    assert compile_active(_tts_model(compiled=False)) is False


def test_compile_active_unknown_model_layout_returns_none() -> None:
    assert compile_active(object()) is None


def test_collect_runtime_info_on_cpu_has_no_gpu_fields() -> None:
    info = collect_runtime_info("cpu", optimize_requested=False)
    assert info["device"] == "cpu"
    assert info["compile_requested"] is False
    assert info["compile_active"] is False
    assert info["torch"]
    assert "gpu_name" not in info


def test_collect_runtime_info_on_cuda_reports_gpu_and_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    props = SimpleNamespace(name="NVIDIA GeForce RTX 4090", major=8, minor=9, total_memory=24 * 1024**3)
    monkeypatch.setattr(runtime_info.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime_info.torch.cuda, "get_device_properties", lambda index: props)
    # A CUDA build of torch on a machine without a GPU fails inside cudnn.version()
    monkeypatch.setattr(runtime_info.torch.backends.cudnn, "version", lambda: 91002)

    def fake_run(*args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(stdout="580.65.06\n")

    monkeypatch.setattr(runtime_info.subprocess, "run", fake_run)

    info = collect_runtime_info("cuda", optimize_requested=True, tts_model=_tts_model(compiled=True))

    assert info["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert info["gpu_compute_capability"] == "8.9"
    assert info["gpu_memory_gb"] == 24.0
    assert info["nvidia_driver"] == "580.65.06"
    assert info["compile_active"] is True


def test_missing_nvidia_smi_gives_no_driver_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(runtime_info.subprocess, "run", missing)
    assert runtime_info._nvidia_driver_version() is None


def test_failing_nvidia_smi_gives_no_driver_version(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: Any, **kwargs: Any) -> None:
        raise subprocess.CalledProcessError(9, "nvidia-smi")

    monkeypatch.setattr(runtime_info.subprocess, "run", failing)
    assert runtime_info._nvidia_driver_version() is None


def test_request_metrics_include_runtime_info(test_engine: VoiceEngine) -> None:
    test_engine._record_runtime_info()

    test_engine.synthesize(text="Hello there.", language="en")
    assert test_engine.last_metrics["runtime"] == test_engine.runtime_info

    list(test_engine.synthesize_streaming(text="Hello there.", language="en"))
    assert test_engine.last_metrics["runtime"]["device"] == "cpu"


def test_requested_compile_that_is_not_active_logs_warning(
    test_engine: VoiceEngine, caplog: pytest.LogCaptureFixture
) -> None:
    test_engine._optimize = True
    test_engine._voxcpm.tts_model = _tts_model(compiled=False)

    with caplog.at_level(logging.WARNING, logger="voice_engine.core.engine"):
        test_engine._record_runtime_info()

    assert test_engine.runtime_info["compile_active"] is False
    assert "torch.compile was requested but is not active" in caplog.text
