"""Modal backend against a fake HTTP transport that mimics src/modal_web.py."""

from __future__ import annotations

import base64
import io
import json

import httpx
import numpy as np
import pytest
import soundfile as sf

from eval.backends import make_backend
from eval.backends.base import BackendError, SynthesisJob
from eval.backends.modal import ModalBackend

URL = "https://ws--voice-cloning-voicecloning-web.modal.run"


def _pcm_b64(samples: int, value: int = 1000) -> str:
    return base64.b64encode(np.full(samples, value, dtype="<i2").tobytes()).decode()


def _ndjson(*messages: dict) -> bytes:
    return b"".join(json.dumps(m).encode() + b"\n" for m in messages)


class FakeModal:
    """Answers every POST /clone with one scripted response and records the requests."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path != "/clone":
            return httpx.Response(404)
        return self.response


def _backend(fake: FakeModal) -> ModalBackend:
    return ModalBackend(URL + "/", "wk-id", "ws-secret", transport=httpx.MockTransport(fake))


def _job(**kw) -> SynthesisJob:
    return SynthesisJob(text="Xin chào", ref_audio_base64="UkVG", language="vi", seed=11, **kw)


def test_stream_collects_audio_and_done_metrics() -> None:
    body = _ndjson(
        {"type": "meta", "sample_rate": 48000, "channels": 1, "format": "pcm_s16le"},
        {"type": "audio", "index": 0, "chunk": _pcm_b64(48000)},
        {"type": "audio", "index": 1, "chunk": _pcm_b64(24000)},
        {"type": "done", "total_chunks": 2, "metrics": {"runtime": {"gpu_name": "NVIDIA L40S"}}},
    )
    fake = FakeModal(httpx.Response(200, content=body, headers={"content-type": "application/x-ndjson"}))
    result = _backend(fake).synthesize(_job(params={"timesteps": 10, "cfg_value": 2.0}))

    assert result.sample_rate == 48000
    assert len(result.audio) == 72000
    assert result.audio[0] == pytest.approx(1000 / 32768)
    assert [a.audio_seconds for a in result.arrivals] == [1.0, 0.5]
    assert result.server_metrics == {"runtime": {"gpu_name": "NVIDIA L40S"}}

    request = fake.requests[0]
    assert str(request.url) == f"{URL}/clone"
    assert request.headers["Modal-Key"] == "wk-id"
    assert request.headers["Modal-Secret"] == "ws-secret"
    assert json.loads(request.content) == {
        "text": "Xin chào",
        "ref_audio_base64": "UkVG",
        "stream": True,
        "language": "vi",
        "timesteps": 10,
        "cfg_value": 2.0,
        "seed": 11,
    }


def test_stream_error_line_raises() -> None:
    body = _ndjson(
        {"type": "meta", "sample_rate": 48000},
        {"type": "audio", "index": 0, "chunk": _pcm_b64(4800)},
        {"type": "error", "error_code": "INFERENCE_ERROR", "message": "Internal error"},
    )
    with pytest.raises(BackendError, match="INFERENCE_ERROR"):
        _backend(FakeModal(httpx.Response(200, content=body))).synthesize(_job())


def test_stream_without_done_is_a_dropped_connection() -> None:
    body = _ndjson(
        {"type": "meta", "sample_rate": 48000},
        {"type": "audio", "index": 0, "chunk": _pcm_b64(10)},
    )
    with pytest.raises(BackendError, match="without a done message"):
        _backend(FakeModal(httpx.Response(200, content=body))).synthesize(_job())


def test_error_status_reports_the_service_error_code() -> None:
    error = {"type": "error", "error_code": "TEXT_TOO_LONG", "message": "Text is too long"}
    with pytest.raises(BackendError, match="HTTP 400 TEXT_TOO_LONG: Text is too long"):
        _backend(FakeModal(httpx.Response(400, json=error))).synthesize(_job())


def test_missing_token_reports_401_clearly() -> None:
    with pytest.raises(BackendError, match="proxy token"):
        _backend(FakeModal(httpx.Response(401, text="missing credentials"))).synthesize(_job())


def test_transport_failure_becomes_backend_error() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    backend = ModalBackend(URL, "wk-id", "ws-secret", transport=httpx.MockTransport(fail))
    with pytest.raises(BackendError, match="ConnectError"):
        backend.synthesize(_job())


def test_whole_file_decodes_wav() -> None:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(4800, dtype=np.float32), 48000, format="WAV", subtype="PCM_16")
    output = {
        "status": "success",
        "audio_base64": base64.b64encode(buf.getvalue()).decode(),
        "format": "wav",
        "sample_rate": 48000,
        "metrics": {"x": 1},
    }
    fake = FakeModal(httpx.Response(200, json=output))
    result = _backend(fake).synthesize(_job(stream=False))

    assert result.sample_rate == 48000
    assert len(result.audio) == 4800
    assert result.server_metrics == {"x": 1}
    assert json.loads(fake.requests[0].content)["stream"] is False


def test_from_env_reads_url_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_URL", URL)
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "wk-id")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "ws-secret")

    assert make_backend("modal").base_url == URL
    assert make_backend("modal", "https://other.modal.run").base_url == "https://other.modal.run"


def test_from_env_without_token_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_URL", URL)
    monkeypatch.delenv("MODAL_PROXY_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_PROXY_TOKEN_SECRET", raising=False)
    with pytest.raises(BackendError, match="MODAL_PROXY_TOKEN_ID"):
        make_backend("modal")
