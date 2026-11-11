"""Tests for CloneService: stream and whole-file flows, cancellation and OOM handling."""

from __future__ import annotations

import base64
import io
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
import torch

from tests.serving.helpers import requires_ffmpeg
from voice_engine.core.config import Settings
from voice_engine.serving.errors import ServingError
from voice_engine.serving.gpu import GpuHealth
from voice_engine.serving.pcm_stream import to_pcm16_bytes
from voice_engine.serving.ref_audio import RefAudioCache
from voice_engine.serving.service import CloneService

pytestmark = requires_ffmpeg  # reference clips go through the real ffmpeg normalization


class _BrokenGpu(GpuHealth):
    """GpuHealth that reports a GPU which did not recover from an OOM."""

    @property
    def needs_restart(self) -> bool:
        return True


@pytest.fixture
def gpu() -> GpuHealth:
    """A fresh GPU health tracker, shared with the service under test."""
    return GpuHealth()


@pytest.fixture
def service(mock_engine: MagicMock, tmp_path: Path, gpu: GpuHealth) -> CloneService:
    """A CloneService over the mocked engine, caching clips in a temporary directory."""
    return CloneService(mock_engine, ref_cache=RefAudioCache(sample_rate=48000, cache_dir=tmp_path), gpu=gpu)


def _gated_stream(
    gate: threading.Event, produced: threading.Event, cancels: list[threading.Event]
) -> Callable[..., Iterator[bytes]]:
    """Engine stream that yields once, waits for ``gate``, then yields two more chunks."""

    def stream(**kwargs: Any) -> Iterator[bytes]:
        cancels.append(kwargs["cancel_event"])
        yield b"\x01\x00"
        gate.wait(timeout=5.0)
        if kwargs["cancel_event"].is_set():
            return
        yield b"\x02\x00"
        yield b"\x03\x00"
        produced.set()

    return stream


def _collect(service: CloneService, payload: dict[str, Any]) -> tuple[list[dict[str, Any]], ServingError]:
    """Run a request that is expected to fail; return the messages yielded and the error."""
    received: list[dict[str, Any]] = []
    with pytest.raises(ServingError) as exc_info:
        for message in service.handle(payload):
            received.append(dict(message))
    return received, exc_info.value


def test_handle_stream_yields_meta_audio_then_done(service: CloneService, wav_b64: str) -> None:
    messages = list(service.handle({"text": "Streaming test", "ref_audio_base64": wav_b64}))
    audio = messages[1:-1]

    assert messages[0] == {"type": "meta", "sample_rate": 48000, "channels": 1, "format": "pcm_s16le"}
    assert [m["type"] for m in audio] == ["audio"] * len(audio)
    assert [m["index"] for m in audio] == list(range(len(audio)))
    assert b"".join(base64.b64decode(m["chunk"]) for m in audio) == to_pcm16_bytes(
        np.concatenate([np.full(2400, 0.2, dtype=np.float32), np.full(2400, -0.2, dtype=np.float32)])
    )
    done = messages[-1]
    assert done["type"] == "done" and done["total_chunks"] == len(audio)
    assert done["metrics"]["total_time_seconds"] == 0.1
    assert done["metrics"]["transport"]["audio_duration_seconds"] == 0.1
    assert "upload_seconds" in done["metrics"]["transport"]


def test_handle_stream_same_clip_reuses_voice_id_and_file(
    service: CloneService, mock_engine: MagicMock, wav_b64: str
) -> None:
    for _ in range(2):
        list(service.handle({"text": "Hi", "ref_audio_base64": wav_b64, "prompt_text": "Hello"}))

    first, second = (call.kwargs for call in mock_engine.synthesize_streaming.call_args_list)
    assert first["voice_id"] == second["voice_id"]
    assert first["reference_wav"] == second["reference_wav"]
    assert first["prompt_text"] == "Hello"


def test_handle_stream_slow_delivery_does_not_pause_generation(
    service: CloneService, mock_engine: MagicMock, wav_b64: str
) -> None:
    gate, produced = threading.Event(), threading.Event()
    mock_engine.synthesize_streaming.side_effect = _gated_stream(gate, produced, [])

    gen = service.handle({"text": "Slow client", "ref_audio_base64": wav_b64})
    assert next(gen)["type"] == "meta"
    assert base64.b64decode(next(gen)["chunk"]) == b"\x01\x00"

    # The generator is suspended at its yield, as it is while the adapter sends a message
    gate.set()
    assert produced.wait(timeout=2.0), "Engine must not wait for the message to be delivered"

    rest = list(gen)
    assert [m["type"] for m in rest] == ["audio", "done"]
    assert base64.b64decode(rest[0]["chunk"]) == b"\x02\x00\x03\x00"
    assert rest[1]["total_chunks"] == 2


def test_handle_stream_closed_early_cancels_engine_and_joins_thread(
    service: CloneService, mock_engine: MagicMock, wav_b64: str
) -> None:
    gate, produced = threading.Event(), threading.Event()
    cancels: list[threading.Event] = []
    mock_engine.synthesize_streaming.side_effect = _gated_stream(gate, produced, cancels)
    threads_before = threading.active_count()

    gen = service.handle({"text": "Abort", "ref_audio_base64": wav_b64})
    next(gen)
    next(gen)
    gate.set()
    gen.close()

    assert cancels[0].is_set()
    assert threading.active_count() == threads_before


def test_handle_invalid_payload_raises_without_message(service: CloneService) -> None:
    received, err = _collect(service, {"text": "", "ref_audio_base64": "abc"})
    assert err.code == "INVALID_PARAM"
    assert received == []


def test_handle_stream_bad_ref_audio_reports_error_then_raises(service: CloneService) -> None:
    received, err = _collect(service, {"text": "Hi", "ref_audio_base64": "not base64!"})
    assert err.code == "REF_AUDIO_INVALID_BASE64"
    assert received == [{"type": "error", "error_code": "REF_AUDIO_INVALID_BASE64", "message": err.message}]


def test_handle_stream_empty_engine_output_raises_inference_error(
    service: CloneService, mock_engine: MagicMock, wav_b64: str
) -> None:
    mock_engine.synthesize_streaming.side_effect = lambda **kwargs: iter(())
    _, err = _collect(service, {"text": "Hi", "ref_audio_base64": wav_b64})
    assert err.code == "INFERENCE_ERROR"


def test_handle_unexpected_engine_error_hides_internal_detail(
    service: CloneService, mock_engine: MagicMock, wav_b64: str
) -> None:
    mock_engine.synthesize.side_effect = ValueError("secret internal detail")
    _, err = _collect(service, {"text": "Hi", "ref_audio_base64": wav_b64, "stream": False})
    assert err.code == "INFERENCE_ERROR"
    assert "secret" not in err.message


def test_handle_stream_oom_reports_error_and_schedules_cleanup(
    service: CloneService, mock_engine: MagicMock, gpu: GpuHealth, wav_b64: str
) -> None:
    def oom_after_first_chunk(**kwargs: Any) -> Iterator[bytes]:
        yield b"\x01\x00"
        raise torch.cuda.OutOfMemoryError("Simulated OOM")

    mock_engine.synthesize_streaming.side_effect = oom_after_first_chunk
    received, err = _collect(service, {"text": "OOM", "ref_audio_base64": wav_b64})

    assert err.code == "CUDA_OOM"
    assert [m["type"] for m in received] == ["meta", "audio", "error"]
    assert received[-1] == {"type": "error", "error_code": "CUDA_OOM", "message": "Out of GPU memory"}
    assert gpu.cleanup_pending

    mock_engine.synthesize_streaming.side_effect = lambda **kwargs: iter([b"\x01\x00"])
    list(service.handle({"text": "Next", "ref_audio_base64": wav_b64}))
    assert not gpu.cleanup_pending


def test_handle_unrecovered_gpu_calls_platform_hook_and_raises(
    mock_engine: MagicMock, tmp_path: Path, wav_b64: str
) -> None:
    restarts: list[bool] = []
    service = CloneService(
        mock_engine,
        ref_cache=RefAudioCache(sample_rate=48000, cache_dir=tmp_path),
        gpu=_BrokenGpu(),
        on_unhealthy=lambda: restarts.append(True),
    )

    received, err = _collect(service, {"text": "Next", "ref_audio_base64": wav_b64})
    assert err.code == "CUDA_OOM"
    assert received == []
    assert service.needs_restart
    assert restarts == [True]
    mock_engine.synthesize_streaming.assert_not_called()


def test_handle_batch_returns_one_wav_result(
    service: CloneService, mock_engine: MagicMock, wav_b64: str
) -> None:
    results = list(
        service.handle({"text": "Batch", "ref_audio_base64": wav_b64, "stream": False, "speed": 1.1})
    )

    assert len(results) == 1
    res = results[0]
    assert (res["status"], res["format"], res["sample_rate"]) == ("success", "wav", 48000)
    assert res["metrics"] == mock_engine.last_metrics
    audio, sr = sf.read(io.BytesIO(base64.b64decode(res["audio_base64"])))
    assert (sr, len(audio)) == (48000, 4800)
    assert mock_engine.synthesize.call_args.kwargs["speed"] == 1.1


def test_handle_batch_oom_raises_without_message(
    service: CloneService, mock_engine: MagicMock, gpu: GpuHealth, wav_b64: str
) -> None:
    mock_engine.synthesize.side_effect = torch.cuda.OutOfMemoryError("Simulated OOM")
    received, err = _collect(service, {"text": "Batch", "ref_audio_base64": wav_b64, "stream": False})
    assert err.code == "CUDA_OOM"
    assert received == []
    assert gpu.cleanup_pending


def test_from_settings_text_limit_is_enforced(mock_engine: MagicMock, tmp_path: Path) -> None:
    settings = Settings(max_text_chars_stream=3, max_text_chars_batch=2, ref_cache_max=1)
    service = CloneService.from_settings(mock_engine, settings, cache_dir=tmp_path)
    _, err = _collect(service, {"text": "abcd", "ref_audio_base64": "abc"})
    assert err.code == "TEXT_TOO_LONG"
