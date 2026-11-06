"""Unit tests for RunPod Serverless handler and protocol validation."""

from __future__ import annotations

import base64
import contextlib
import io
import queue
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
import torch

import runpod_handler as rh


def _make_dummy_wav_base64(duration_sec: float = 2.0, sr: int = 48000) -> str:
    """Generate in-memory WAV audio encoded in Base64 for tests."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sine, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def dummy_wav_b64() -> str:
    """Return fixture for 2-second valid Base64 WAV."""
    return _make_dummy_wav_base64()


@pytest.fixture
def mock_engine() -> MagicMock:
    """Provide a mocked VoiceEngine instance."""
    engine = MagicMock()
    engine.sample_rate = 48000
    engine.last_metrics = {
        "total_time_seconds": 0.1,
        "real_time_factor": 0.05,
    }

    chunk_1 = np.ones((2400,), dtype=np.float32) * 0.2
    chunk_2 = np.ones((2400,), dtype=np.float32) * -0.2

    def mock_synthesize_streaming(**kwargs: Any):
        yield chunk_1
        yield chunk_2

    engine.synthesize_streaming.side_effect = mock_synthesize_streaming
    engine.synthesize.return_value = np.ones((4800,), dtype=np.float32) * 0.1
    return engine


def test_validate_and_prepare_valid_stream(dummy_wav_b64: str):
    """Verify validation succeeds for standard streaming payload."""
    inp = {
        "text": "Hello world",
        "ref_audio_base64": dummy_wav_b64,
        "stream": True,
        "language": "vi",
        "timesteps": 15,
        "cfg_value": 2.5,
        "seed": 42,
    }
    result = rh.validate_and_prepare(inp)
    assert result["text"] == "Hello world"
    assert result["stream"] is True
    assert result["language"] == "vi"
    assert result["timesteps"] == 15
    assert result["cfg_value"] == 2.5
    assert result["seed"] == 42


def test_validate_and_prepare_valid_batch(dummy_wav_b64: str):
    """Verify validation succeeds for batch payload with speed."""
    inp = {
        "text": "Batch speech",
        "ref_audio_base64": dummy_wav_b64,
        "stream": False,
        "speed": 1.25,
    }
    result = rh.validate_and_prepare(inp)
    assert result["stream"] is False
    assert result["speed"] == 1.25


@pytest.mark.parametrize(
    "payload,err_code",
    [
        (None, "INVALID_PARAM"),
        ([], "INVALID_PARAM"),
        ({"text": "A"}, "INVALID_PARAM"),  # Missing ref_audio_base64
        ({"ref_audio_base64": "abc"}, "INVALID_PARAM"),  # Missing text
        ({"text": "  ", "ref_audio_base64": "abc"}, "INVALID_PARAM"),  # Empty text
        ({"text": "A", "ref_audio_base64": ""}, "INVALID_PARAM"),  # Empty audio
        ({"text": "A", "ref_audio_base64": "abc", "action": "clone"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "voice_description": "v"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "ref_audio_url": "http"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "stream": "true"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "stream": True, "speed": 1.2}, "INVALID_PARAM"),
        ({"text": "A" * 1501, "ref_audio_base64": "abc", "stream": True}, "TEXT_TOO_LONG"),
        ({"text": "A" * 501, "ref_audio_base64": "abc", "stream": False}, "TEXT_TOO_LONG_FOR_BATCH"),
    ],
)
def test_validate_and_prepare_invalid_inputs(payload: Any, err_code: str):
    """Verify that invalid inputs raise WorkerError with expected code."""
    with pytest.raises(rh.WorkerError) as exc_info:
        rh.validate_and_prepare(payload)
    assert exc_info.value.code == err_code


def test_handler_streaming_execution(
    mock_engine: MagicMock,
    dummy_wav_b64: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify streaming generation yields meta, audio, and done chunks."""
    monkeypatch.setattr(rh, "engine", mock_engine)
    job = {
        "input": {
            "text": "Streaming test",
            "ref_audio_base64": dummy_wav_b64,
            "stream": True,
        }
    }
    chunks = list(rh.handler(job))
    audio = chunks[1:-1]
    assert chunks[0]["type"] == "meta"
    assert chunks[0]["sample_rate"] == 48000
    assert [c["type"] for c in audio] == ["audio"] * len(audio)
    assert [c["index"] for c in audio] == list(range(len(audio)))
    assert b"".join(base64.b64decode(c["chunk"]) for c in audio) == rh.to_pcm16_bytes(
        np.concatenate([np.full(2400, 0.2, dtype=np.float32), np.full(2400, -0.2, dtype=np.float32)])
    )
    done = chunks[-1]
    assert done["type"] == "done" and done["total_chunks"] == len(audio)
    assert done["metrics"]["total_time_seconds"] == 0.1
    assert done["metrics"]["transport"]["audio_duration_seconds"] == 0.1


def _gated_stream(gate: threading.Event, produced: threading.Event, cancels: list[threading.Event]):
    """Build an engine stream that yields once, waits for ``gate``, then yields two more chunks."""

    def stream(**kwargs: Any):
        cancels.append(kwargs["cancel_event"])
        yield b"\x01\x00"
        gate.wait(timeout=5.0)
        if kwargs["cancel_event"].is_set():
            return
        yield b"\x02\x00"
        yield b"\x03\x00"
        produced.set()

    return stream


def test_stream_generation_continues_during_upload(
    mock_engine: MagicMock,
    dummy_wav_b64: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """The engine keeps generating while an upload is in flight, and the backlog is joined."""
    monkeypatch.setattr(rh, "engine", mock_engine)
    gate, produced = threading.Event(), threading.Event()
    mock_engine.synthesize_streaming.side_effect = _gated_stream(gate, produced, [])

    gen = rh.handler({"input": {"text": "Slow upload", "ref_audio_base64": dummy_wav_b64}})
    assert next(gen)["type"] == "meta"
    first = next(gen)
    assert base64.b64decode(first["chunk"]) == b"\x01\x00"

    # The handler is suspended at its yield, as it is while the SDK posts `first`
    gate.set()
    assert produced.wait(timeout=2.0), "Engine must not wait for the upload to finish"

    rest = list(gen)
    assert [c["type"] for c in rest] == ["audio", "done"]
    assert base64.b64decode(rest[0]["chunk"]) == b"\x02\x00\x03\x00"
    assert rest[1]["total_chunks"] == 2


def test_stream_batches_are_capped(monkeypatch: pytest.MonkeyPatch):
    """A long backlog is split so a single stream message stays bounded."""
    monkeypatch.setattr(rh, "MAX_STREAM_BATCH_BYTES", 4)
    pending: queue.SimpleQueue[Any] = queue.SimpleQueue()
    for part in (b"aa", b"bb", b"cc"):
        pending.put(part)
    pending.put(rh._STREAM_END)

    assert list(rh._iter_pcm_batches(pending)) == [b"aabb", b"cc"]


def test_stream_closed_early_stops_engine(
    mock_engine: MagicMock,
    dummy_wav_b64: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Closing the handler cancels the engine and waits for its thread to exit."""
    monkeypatch.setattr(rh, "engine", mock_engine)
    gate, produced = threading.Event(), threading.Event()
    cancels: list[threading.Event] = []
    mock_engine.synthesize_streaming.side_effect = _gated_stream(gate, produced, cancels)
    threads_before = threading.active_count()

    gen = rh.handler({"input": {"text": "Abort", "ref_audio_base64": dummy_wav_b64}})
    next(gen)
    next(gen)
    gate.set()
    gen.close()

    assert cancels[0].is_set()
    assert threading.active_count() == threads_before


def test_stream_oom_during_generation_reaches_handler(
    mock_engine: MagicMock,
    dummy_wav_b64: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """An OOM raised on the engine thread still triggers the handler's OOM recovery."""
    monkeypatch.setattr(rh, "engine", mock_engine)
    monkeypatch.setattr(rh, "_pending_oom_cleanup", False)

    def stream(**kwargs: Any):
        yield b"\x01\x00"
        raise torch.cuda.OutOfMemoryError("Simulated OOM")

    mock_engine.synthesize_streaming.side_effect = stream

    received: list[dict[str, Any]] = []
    with pytest.raises(rh.WorkerError) as exc_info:
        for item in rh.handler({"input": {"text": "OOM", "ref_audio_base64": dummy_wav_b64}}):
            received.append(item)

    assert exc_info.value.code == "CUDA_OOM"
    assert received[-1]["type"] == "error"
    assert received[-1]["error_code"] == "CUDA_OOM"
    assert rh._pending_oom_cleanup is True


def test_handler_batch_execution(
    mock_engine: MagicMock,
    dummy_wav_b64: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify batch synthesis yields single result dict."""
    monkeypatch.setattr(rh, "engine", mock_engine)
    job = {
        "input": {
            "text": "Batch test",
            "ref_audio_base64": dummy_wav_b64,
            "stream": False,
        }
    }
    results = list(rh.handler(job))
    assert len(results) == 1
    res = results[0]
    assert res["status"] == "success"
    assert "audio_base64" in res
    assert res["sample_rate"] == 48000
    assert res["metrics"] == mock_engine.last_metrics


def test_cache_key_generation(dummy_wav_b64: str):
    """Verify deterministic cache key generation and prompt_text differentiation."""
    k1 = rh.make_cache_key(dummy_wav_b64, "Text A")
    k2 = rh.make_cache_key(dummy_wav_b64, "Text A")
    k3 = rh.make_cache_key(dummy_wav_b64, "Text B")
    assert k1 == k2
    assert k1 != k3
    assert len(k1) == 32


def test_handler_oom_recovery_flow(
    mock_engine: MagicMock,
    dummy_wav_b64: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify OOM detection sets pending cleanup flag and cleans up on subsequent request."""
    monkeypatch.setattr(rh, "engine", mock_engine)

    def oom_call(**kwargs: Any):
        raise torch.cuda.OutOfMemoryError("Simulated OOM")

    mock_engine.synthesize_streaming.side_effect = oom_call
    job = {
        "input": {
            "text": "OOM trigger",
            "ref_audio_base64": dummy_wav_b64,
            "stream": True,
        }
    }

    with pytest.raises(rh.WorkerError) as exc_info:
        list(rh.handler(job))
    assert exc_info.value.code == "CUDA_OOM"
    assert rh._pending_oom_cleanup is True

    # Next call resets _pending_oom_cleanup
    def normal_call(**kwargs: Any):
        yield np.ones((100,), dtype=np.float32)

    mock_engine.synthesize_streaming.side_effect = normal_call
    list(rh.handler(job))
    assert rh._pending_oom_cleanup is False


def test_worker_restart_when_unhealthy(
    dummy_wav_b64: str,
    mock_engine: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify os._exit(1) is called when _needs_restart flag is set."""
    monkeypatch.setattr(rh, "engine", mock_engine)
    job = {
        "input": {
            "text": "Test restart",
            "ref_audio_base64": dummy_wav_b64,
        }
    }
    with patch("os._exit") as mock_exit:
        mock_exit.side_effect = SystemExit(1)
        rh._needs_restart = True
        with contextlib.suppress(SystemExit):
            list(rh.handler(job))
        mock_exit.assert_called_once_with(1)
        rh._needs_restart = False
