"""Tests for the RunPod adapter. The Voice Cloning logic itself is tested in tests/serving/."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

import runpod_handler as rh
from tests.serving.helpers import make_wav_base64, requires_ffmpeg
from voice_engine.serving import CloneService, GpuHealth, RefAudioCache, ServingError


class _BrokenGpu(GpuHealth):
    """GpuHealth that reports a GPU which did not recover from an OOM."""

    @property
    def needs_restart(self) -> bool:
        return True


@pytest.fixture
def engine() -> MagicMock:
    """A VoiceEngine stand-in that streams one chunk."""
    mock = MagicMock()
    mock.sample_rate = 48000
    mock.last_metrics = {"total_time_seconds": 0.1}

    def synthesize_streaming(**kwargs: Any) -> Iterator[np.ndarray]:
        yield np.full(2400, 0.2, dtype=np.float32)

    mock.synthesize_streaming.side_effect = synthesize_streaming
    return mock


@requires_ffmpeg
def test_handler_stream_job_yields_service_messages(engine: MagicMock, tmp_path: Path) -> None:
    service = CloneService(engine, ref_cache=RefAudioCache(sample_rate=48000, cache_dir=tmp_path))
    handler = rh.make_handler(service)

    messages = list(handler({"input": {"text": "Hello", "ref_audio_base64": make_wav_base64()}}))
    assert [m["type"] for m in messages] == ["meta", "audio", "done"]


def test_handler_job_without_input_raises_invalid_param(engine: MagicMock) -> None:
    handler = rh.make_handler(CloneService(engine))
    with pytest.raises(ServingError) as exc_info:
        list(handler({}))
    assert exc_info.value.code == "INVALID_PARAM"
    assert str(exc_info.value).startswith("INVALID_PARAM: ")


def test_handler_unrecovered_gpu_exits_process(engine: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    monkeypatch.setattr(rh.os, "_exit", exits.append)
    service = CloneService(engine, gpu=_BrokenGpu(), on_unhealthy=rh.replace_worker)

    with pytest.raises(ServingError):
        list(rh.make_handler(service)({"input": {"text": "Hi", "ref_audio_base64": "abc"}}))
    assert exits == [1]


def test_main_engine_failure_exits_before_starting_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    start = MagicMock()
    monkeypatch.setattr(rh.runpod.serverless, "start", start)

    def broken_load() -> None:
        raise RuntimeError("weights missing")

    monkeypatch.setattr(rh, "load_engine", broken_load)

    with pytest.raises(SystemExit) as exc_info:
        rh.main()
    assert exc_info.value.code == 1
    start.assert_not_called()


def test_main_ready_engine_starts_worker_with_aggregate_stream(
    engine: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = MagicMock()
    monkeypatch.setattr(rh.runpod.serverless, "start", start)
    monkeypatch.setattr(rh, "load_engine", lambda: engine)

    rh.main()

    config = start.call_args.args[0]
    assert config["return_aggregate_stream"] is True
    assert callable(config["handler"])
