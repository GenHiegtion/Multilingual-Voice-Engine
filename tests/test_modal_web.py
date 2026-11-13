"""Tests for the Modal HTTP layer. The Voice Cloning logic itself is tested in tests/serving/."""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import modal_web
from tests.serving.helpers import make_wav_base64, requires_ffmpeg
from voice_engine.serving import CloneService, GpuHealth, RefAudioCache

RUNTIME = {"device": "cuda", "gpu_name": "NVIDIA L40S"}


class _BrokenGpu(GpuHealth):
    """GpuHealth that reports a GPU which did not recover from an OOM."""

    @property
    def needs_restart(self) -> bool:
        return True


@pytest.fixture
def engine() -> MagicMock:
    """A VoiceEngine stand-in that streams two chunks and returns a short clip."""
    mock = MagicMock()
    mock.sample_rate = 48000
    mock.last_metrics = {"total_time_seconds": 0.1}

    def synthesize_streaming(**kwargs: Any) -> Iterator[np.ndarray]:
        yield np.full(2400, 0.2, dtype=np.float32)
        yield np.full(2400, -0.2, dtype=np.float32)

    mock.synthesize_streaming.side_effect = synthesize_streaming
    mock.synthesize.return_value = np.full(4800, 0.1, dtype=np.float32)
    return mock


def _client(engine: MagicMock, tmp_path: Path, gpu: GpuHealth | None = None) -> TestClient:
    service = CloneService(
        engine,
        ref_cache=RefAudioCache(sample_rate=48000, cache_dir=tmp_path),
        gpu=gpu,
        on_unhealthy=lambda: None,
    )
    return TestClient(modal_web.create_web_app(service, RUNTIME))


def _lines(body: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in body.splitlines() if line]


def test_health_reports_runtime_info(engine: MagicMock, tmp_path: Path) -> None:
    response = _client(engine, tmp_path).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "runtime": RUNTIME}


@requires_ffmpeg
def test_clone_stream_returns_ndjson_meta_audio_done(engine: MagicMock, tmp_path: Path) -> None:
    payload = {"text": "Xin chào.", "ref_audio_base64": make_wav_base64(), "seed": 7}
    response = _client(engine, tmp_path).post("/clone", json=payload)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(modal_web.NDJSON_MEDIA_TYPE)
    messages = _lines(response.text)
    # Both engine chunks arrive as one or two audio messages, depending on timing
    assert messages[0]["type"] == "meta"
    assert messages[0]["sample_rate"] == 48000
    assert messages[-1]["type"] == "done"
    audio = messages[1:-1]
    assert audio and all(m["type"] == "audio" for m in audio)
    assert sum(len(base64.b64decode(m["chunk"])) for m in audio) == 2 * 2 * 2400  # PCM16: 2 bytes/sample
    assert engine.synthesize_streaming.call_args.kwargs["seed"] == 7


@requires_ffmpeg
def test_clone_stream_engine_failure_ends_body_with_error_line(engine: MagicMock, tmp_path: Path) -> None:
    def failing(**kwargs: Any) -> Iterator[np.ndarray]:
        yield np.full(2400, 0.2, dtype=np.float32)
        raise RuntimeError("kernel crashed")

    engine.synthesize_streaming.side_effect = failing
    payload = {"text": "Xin chào.", "ref_audio_base64": make_wav_base64()}
    response = _client(engine, tmp_path).post("/clone", json=payload)

    assert response.status_code == 200  # Headers were sent before the failure
    messages = _lines(response.text)
    assert [m["type"] for m in messages] == ["meta", "audio", "error"]
    assert messages[-1]["error_code"] == "INFERENCE_ERROR"
    assert "kernel crashed" not in response.text


@requires_ffmpeg
def test_clone_whole_file_returns_json_result(engine: MagicMock, tmp_path: Path) -> None:
    payload = {"text": "Xin chào.", "ref_audio_base64": make_wav_base64(), "stream": False}
    response = _client(engine, tmp_path).post("/clone", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert base64.b64decode(body["audio_base64"])[:4] == b"RIFF"


def test_clone_invalid_request_returns_400_error(engine: MagicMock, tmp_path: Path) -> None:
    response = _client(engine, tmp_path).post("/clone", json={"ref_audio_base64": "AAAA"})

    assert response.status_code == 400
    assert response.json() == {
        "type": "error",
        "error_code": "INVALID_PARAM",
        "message": "Missing required parameter 'text'",
    }


def test_clone_body_that_is_not_json_returns_400(engine: MagicMock, tmp_path: Path) -> None:
    response = _client(engine, tmp_path).post("/clone", content=b"not json")
    assert response.status_code == 400
    assert response.json()["error_code"] == "INVALID_PARAM"


def test_clone_stream_bad_reference_clip_returns_400_before_streaming(
    engine: MagicMock, tmp_path: Path
) -> None:
    payload = {"text": "Xin chào.", "ref_audio_base64": "!!not base64!!"}
    response = _client(engine, tmp_path).post("/clone", json=payload)

    assert response.status_code == 400
    assert response.json()["error_code"] == "REF_AUDIO_INVALID_BASE64"
    engine.synthesize_streaming.assert_not_called()


def test_clone_unrecovered_gpu_returns_503(engine: MagicMock, tmp_path: Path) -> None:
    payload = {"text": "Xin chào.", "ref_audio_base64": "AAAA"}
    response = _client(engine, tmp_path, gpu=_BrokenGpu()).post("/clone", json=payload)

    assert response.status_code == 503
    assert response.json()["error_code"] == "CUDA_OOM"


def test_error_status_maps_server_faults_to_5xx() -> None:
    assert modal_web.error_status("CUDA_OOM") == 503
    assert modal_web.error_status("INFERENCE_ERROR") == 500
    assert modal_web.error_status("TEXT_TOO_LONG") == 400


def test_close_later_waits_for_the_running_step_then_closes() -> None:
    release = threading.Event()
    closed = threading.Event()

    def messages() -> Iterator[dict[str, Any]]:
        try:
            release.wait(timeout=5)
            yield {"type": "audio"}
            yield {"type": "audio"}
        finally:
            closed.set()

    blocking = modal_web._BlockingMessages(messages())
    step = threading.Thread(target=blocking.step)
    step.start()

    blocking.close_later()
    assert not closed.wait(timeout=0.2)  # A step is still running, so closing must wait

    release.set()
    step.join(timeout=5)
    assert closed.wait(timeout=5)
