"""Tests for the audio.cpp experiment's HTTP layer, against a fake audiocpp_server."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import audiocpp_web
from tests.serving.helpers import make_wav_base64, requires_ffmpeg

RUNTIME = {"engine": "audio.cpp"}
PCM = base64.b64encode(np.full(4800, 1000, dtype="<i2").tobytes()).decode()
DELTA = {"type": "speech.audio.delta", "audio": PCM}
DONE = {"type": "speech.audio.done", "timing": {"ttft_ms": 1.0}}


def _sse(*events: dict, done: bool = True) -> bytes:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


class FakeServer:
    """Answers every speech request with one scripted response and records the request bodies."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        self.bodies.append(json.loads(request.content))
        return self.response


def _client(server, tmp_path: Path) -> TestClient:
    transport = httpx.MockTransport(server)
    return TestClient(audiocpp_web.create_web_app("http://audiocpp", RUNTIME, transport, tmp_path))


def _post(client: TestClient, **fields) -> httpx.Response:
    return client.post("/clone", json={"text": "Xin chào", "ref_audio_base64": make_wav_base64(), **fields})


def _lines(response: httpx.Response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines()]


@requires_ffmpeg
def test_stream_is_translated_to_ndjson(tmp_path: Path) -> None:
    server = FakeServer(httpx.Response(200, content=_sse(DELTA, DELTA, DONE)))
    response = _post(_client(server, tmp_path), timesteps=8, cfg_value=1.5, seed=11, language="vi")

    meta, first, second, done = _lines(response)
    assert meta == {"type": "meta", "sample_rate": 48000, "channels": 1, "format": "pcm_s16le"}
    assert (first["index"], second["index"], first["chunk"]) == (0, 1, PCM)
    assert done["total_chunks"] == 2
    assert done["metrics"]["audio_duration_seconds"] == 0.2
    assert done["metrics"]["runtime"] == RUNTIME

    body = server.bodies[0]
    assert body["seed"] == 11
    assert body["options"]["num_inference_steps"] == 8
    assert body["options"]["guidance_scale"] == 1.5
    assert body["options"]["retry_badcase"] is False
    assert Path(body["voice_ref"]["path"]).exists()
    assert "reference_text" not in body


@requires_ffmpeg
def test_prompt_text_selects_continuation_cloning(tmp_path: Path) -> None:
    server = FakeServer(httpx.Response(200, content=_sse(DELTA, DONE)))
    _post(_client(server, tmp_path), prompt_text="Lời mẫu")
    assert server.bodies[0]["reference_text"] == "Lời mẫu"
    assert server.bodies[0]["options"]["ultimate_clone"] is True


@requires_ffmpeg
@pytest.mark.parametrize(
    "body",
    [
        _sse(DELTA, {"type": "error", "error": {"message": "out of memory"}}, done=False),
        _sse(DELTA, done=False),
    ],
)
def test_failed_stream_ends_with_an_error_line(tmp_path: Path, body: bytes) -> None:
    response = _post(_client(FakeServer(httpx.Response(200, content=body)), tmp_path))
    assert _lines(response)[-1]["error_code"] == "INFERENCE_ERROR"


@requires_ffmpeg
def test_rejected_request_is_an_http_error(tmp_path: Path) -> None:
    server = FakeServer(httpx.Response(400, json={"error": {"message": "unknown option"}}))
    response = _post(_client(server, tmp_path))
    assert response.status_code == 500
    assert "unknown option" in response.json()["message"]


def test_client_errors_return_400(tmp_path: Path) -> None:
    client = _client(FakeServer(httpx.Response(200)), tmp_path)
    assert _post(client, stream=False).json()["error_code"] == "INVALID_INPUT"
    bad = _post(client, ref_audio_base64="not base64!")
    assert (bad.status_code, bad.json()["error_code"]) == (400, "REF_AUDIO_INVALID_BASE64")


def test_health_reports_a_dead_server(tmp_path: Path) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert _client(FakeServer(httpx.Response(200)), tmp_path).get("/health").status_code == 200
    assert _client(refuse, tmp_path).get("/health").status_code == 503
