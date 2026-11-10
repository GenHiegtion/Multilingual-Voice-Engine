"""RunPod backend against a fake HTTP transport that mimics src/runpod_handler.py."""

from __future__ import annotations

import base64
import io
import json

import httpx
import numpy as np
import pytest
import soundfile as sf

from eval.backends.base import BackendError, SynthesisJob
from eval.backends.runpod import RunpodBackend


def _pcm_b64(samples: int, value: int = 1000) -> str:
    return base64.b64encode(np.full(samples, value, dtype="<i2").tobytes()).decode()


class FakeRunpod:
    """Serves /run then a scripted sequence of /stream responses."""

    def __init__(self, polls: list[dict]) -> None:
        self.polls = list(polls)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.endswith("/run"):
            return httpx.Response(200, json={"id": "job-1", "status": "IN_QUEUE"})
        if "/stream/" in path:
            return httpx.Response(200, json=self.polls.pop(0))
        if "/cancel/" in path:
            return httpx.Response(200, json={"status": "CANCELLED"})
        if path.endswith("/runsync"):
            buf = io.BytesIO()
            sf.write(buf, np.zeros(4800, dtype=np.float32), 48000, format="WAV", subtype="PCM_16")
            out = {"audio_base64": base64.b64encode(buf.getvalue()).decode(), "metrics": {"x": 1}}
            return httpx.Response(200, json={"id": "job-2", "status": "COMPLETED", "output": out})
        return httpx.Response(404)


def _backend(fake: FakeRunpod) -> RunpodBackend:
    return RunpodBackend(api_key="k", endpoint_id="ep", poll_interval=0, transport=httpx.MockTransport(fake))


def _job(**kw) -> SynthesisJob:
    return SynthesisJob(text="Xin chào", ref_audio_base64="UkVG", language="vi", seed=11, **kw)


def test_stream_collects_audio_and_done_metrics() -> None:
    fake = FakeRunpod(
        [
            {"status": "IN_PROGRESS", "stream": []},
            {
                "status": "IN_PROGRESS",
                "stream": [
                    {"output": {"type": "meta", "sample_rate": 48000}},
                    {"output": {"type": "audio", "index": 0, "chunk": _pcm_b64(48000)}},
                ],
            },
            {
                "status": "COMPLETED",
                "stream": [
                    {"output": {"type": "audio", "index": 1, "chunk": _pcm_b64(24000)}},
                    {"output": {"type": "done", "total_chunks": 2, "metrics": {"blocks": []}}},
                ],
            },
        ]
    )
    result = _backend(fake).synthesize(_job(params={"timesteps": 10, "cfg_value": 2.0}))

    assert result.sample_rate == 48000
    assert len(result.audio) == 72000
    assert result.audio[0] == pytest.approx(1000 / 32768)
    assert [a.audio_seconds for a in result.arrivals] == [1.0, 0.5]
    assert result.server_metrics == {"blocks": []}

    sent = json.loads(fake.requests[0].content)["input"]
    assert sent == {
        "text": "Xin chào",
        "ref_audio_base64": "UkVG",
        "stream": True,
        "language": "vi",
        "timesteps": 10,
        "cfg_value": 2.0,
        "seed": 11,
    }
    assert fake.requests[0].headers["authorization"] == "Bearer k"


def test_worker_error_item_raises_and_cancels() -> None:
    fake = FakeRunpod(
        [
            {
                "status": "IN_PROGRESS",
                "stream": [{"output": {"type": "error", "error_code": "X", "message": "boom"}}],
            }
        ]
    )
    with pytest.raises(BackendError, match="X: boom"):
        _backend(fake).synthesize(_job())
    assert fake.requests[-1].url.path.endswith("/cancel/job-1")


def test_failed_job_status_raises() -> None:
    fake = FakeRunpod([{"status": "FAILED", "error": "handler crashed"}])
    with pytest.raises(BackendError, match="FAILED"):
        _backend(fake).synthesize(_job())


def test_http_error_raises() -> None:
    backend = RunpodBackend(
        api_key="k", endpoint_id="ep", transport=httpx.MockTransport(lambda r: httpx.Response(401, text="no"))
    )
    with pytest.raises(BackendError, match="HTTP 401"):
        backend.synthesize(_job())


def test_batch_decodes_wav() -> None:
    result = _backend(FakeRunpod([])).synthesize(_job(stream=False))
    assert result.sample_rate == 48000
    assert len(result.audio) == 4800
    assert result.server_metrics == {"x": 1}


def test_missing_credentials() -> None:
    with pytest.raises(BackendError, match="RUNPOD_API_KEY"):
        RunpodBackend(api_key="", endpoint_id="ep")
