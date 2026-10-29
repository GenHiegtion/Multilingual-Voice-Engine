"""Unit tests for RunPod Serverless handler and protocol validation."""

from __future__ import annotations

import base64
import contextlib
import io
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
    assert len(chunks) == 4
    assert chunks[0]["type"] == "meta"
    assert chunks[0]["sample_rate"] == 48000
    assert chunks[1]["type"] == "audio" and chunks[1]["index"] == 0
    assert chunks[2]["type"] == "audio" and chunks[2]["index"] == 1
    assert chunks[3]["type"] == "done" and chunks[3]["total_chunks"] == 2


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
