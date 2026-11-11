"""Integration tests for FastAPI REST API endpoints."""

from __future__ import annotations

import io
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from voice_engine.api.app import create_app
from voice_engine.core.config import Settings
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import WarmupError


def test_health_endpoint(api_client: TestClient):
    """Verify GET /health returns system status and diagnostics non-blockingly."""
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "supported_languages" in data
    assert "vi" in data["supported_languages"]


def test_failed_warmup_does_not_stop_server_startup(
    test_engine: VoiceEngine, test_settings: Settings
) -> None:
    def broken_warmup() -> None:
        raise WarmupError("Warm-up synthesis failed")

    test_engine.warmup = broken_warmup  # type: ignore[method-assign]
    with TestClient(create_app(engine=test_engine, config=test_settings)) as client:
        assert client.get("/health").status_code == 200


def test_list_models_endpoint(api_client: TestClient):
    """Verify GET /v1/models returns OpenAI-compatible models list."""
    resp = api_client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert len(data["data"]) >= 1
    assert data["data"][0]["id"] == "voice-engine"


def test_tts_speech_endpoint_wav(api_client: TestClient):
    """Verify POST /v1/audio/speech returns audio/wav file."""
    payload = {
        "model": "voice-engine",
        "input": "Hello, testing API synthesis",
        "language": "en",
        "stream": False,
    }
    resp = api_client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert len(resp.content) > 44


def test_tts_speech_endpoint_with_speed(api_client: TestClient):
    """Verify POST /v1/audio/speech with speed modifier works."""
    payload = {
        "model": "voice-engine",
        "input": "Testing speed modifier",
        "language": "en",
        "speed": 1.5,
    }
    resp = api_client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert len(resp.content) > 44


def test_tts_speech_endpoint_streaming(api_client: TestClient):
    """Verify POST /v1/audio/speech with stream=True returns raw PCM audio/pcm."""
    payload = {
        "model": "voice-engine",
        "input": "Testing streaming speech",
        "language": "en",
        "stream": True,
    }
    resp = api_client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/pcm"
    assert len(resp.content) > 0
    # Must be valid int16 stream (multiple of 2 bytes)
    assert len(resp.content) % 2 == 0


def test_tts_speech_endpoint_auto_language(api_client: TestClient):
    """Verify POST /v1/audio/speech works with language='auto'."""
    payload = {
        "model": "voice-engine",
        "input": "Xin chào, this is auto language test",
        "language": "auto",
        "stream": False,
    }
    resp = api_client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert len(resp.content) > 44


def test_tts_speech_unsupported_language_returns_400(api_client: TestClient):
    """Verify UnsupportedLanguageError is mapped to HTTP 400."""
    payload = {
        "model": "voice-engine",
        "input": "Hello",
        "language": "unsupported_xyz",
    }
    resp = api_client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 400
    data = resp.json()
    assert data["error_type"] == "UnsupportedLanguageError"
    assert "Unsupported language" in data["detail"]


def test_tts_speech_audio_too_long_returns_413(api_client: TestClient):
    """Verify AudioTooLongError is mapped to HTTP 413."""
    # Settings max_audio_seconds=30 -> 12 chars/sec = 360 chars
    huge_text = "lorem ipsum dolor sit amet " * 50
    payload = {
        "model": "voice-engine",
        "input": huge_text,
        "language": "en",
    }
    resp = api_client.post("/v1/audio/speech", json=payload)
    assert resp.status_code == 413
    data = resp.json()
    assert data["error_type"] == "AudioTooLongError"
    assert "exceeds maximum allowed duration limit" in data["detail"]


def test_tts_speech_timeout_returns_408(api_client: TestClient, test_engine: VoiceEngine):
    """Verify timeout in threadpool inference is caught and mapped to HTTP 408."""
    # Temporarily set timeout to very short duration
    test_engine.config.request_timeout = 0.05

    def _slow_synthesize(*args, **kwargs):
        time.sleep(0.3)
        return test_engine.synthesize(*args, **kwargs)

    with patch.object(test_engine, "synthesize", side_effect=_slow_synthesize):
        payload = {
            "model": "voice-engine",
            "input": "Testing slow synthesis timeout",
            "language": "en",
        }
        resp = api_client.post("/v1/audio/speech", json=payload)
        assert resp.status_code == 408
        data = resp.json()
        assert data["error_type"] == "InferenceTimeoutError"
        assert "timed out" in data["detail"].lower()


def test_voice_design_endpoint(api_client: TestClient):
    """Verify POST /v1/voice/design returns audio/wav."""
    payload = {
        "text": "Xin chào, tôi là giọng được thiết kế",
        "voice_description": "Giọng nữ nhẹ nhàng, truyền cảm",
        "language": "vi",
    }
    resp = api_client.post("/v1/voice/design", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert len(resp.content) > 44


def test_voice_design_streaming_endpoint(api_client: TestClient):
    """Verify POST /v1/voice/design with stream=True returns raw PCM audio/pcm."""
    payload = {
        "text": "Xin chào, tôi là giọng được thiết kế streaming",
        "voice_description": "Giọng nữ nhẹ nhàng",
        "language": "vi",
        "stream": True,
    }
    resp = api_client.post("/v1/voice/design", json=payload)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/pcm"
    assert len(resp.content) > 0
    assert len(resp.content) % 2 == 0


def test_voice_clone_endpoint(api_client: TestClient):
    """Verify POST /v1/voice/clone accepts multipart upload and returns audio/wav."""
    dummy_wav = io.BytesIO(b"RIFF dummy wav binary data header")
    files = {"audio_file": ("sample.wav", dummy_wav, "audio/wav")}
    data = {
        "text": "Nội dung clone giọng nói",
        "language": "vi",
        "voice_description": "Trang trọng",
        "stream": "false",
    }
    resp = api_client.post("/v1/voice/clone", files=files, data=data)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"


def test_voice_clone_streaming_endpoint(api_client: TestClient):
    """Verify POST /v1/voice/clone with stream=True returns raw PCM audio/pcm."""
    dummy_wav = io.BytesIO(b"RIFF dummy wav binary data header")
    files = {"audio_file": ("sample.wav", dummy_wav, "audio/wav")}
    data = {
        "text": "Nội dung clone giọng nói streaming",
        "language": "vi",
        "voice_description": "Trang trọng",
        "stream": "true",
    }
    resp = api_client.post("/v1/voice/clone", files=files, data=data)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/pcm"
    assert len(resp.content) > 0
    assert len(resp.content) % 2 == 0


def test_batch_endpoint(api_client: TestClient):
    """Verify POST /v1/batch synthesizes multiple texts."""
    payload = {
        "texts": ["Sentence 1", "Sentence 2"],
        "language": "en",
    }
    resp = api_client.post("/v1/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 2
    assert data["successful"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0]["status"] == "success"


def test_create_app_with_ui(test_engine: VoiceEngine, test_settings: Settings):
    """Verify create_app(with_ui=True) mounts Gradio and retains API routes."""
    from voice_engine.api.app import create_app

    app = create_app(engine=test_engine, config=test_settings, with_ui=True)
    client = TestClient(app)

    # API endpoints must still be accessible
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "healthy"

    # Root endpoint should serve Gradio UI (HTML)
    root_resp = client.get("/")
    assert root_resp.status_code == 200


def test_inference_lock_initialized(api_client: TestClient):
    """Verify inference_lock is initialized on app.state."""
    import asyncio

    app = api_client.app
    assert hasattr(app.state, "inference_lock")
    assert isinstance(app.state.inference_lock, asyncio.Lock)


def test_voice_clone_unsupported_format_returns_400(api_client: TestClient):
    """Verify uploading an invalid format (e.g. .txt) returns HTTP 400."""
    dummy_text_file = io.BytesIO(b"not an audio file")
    files = {"audio_file": ("sample.txt", dummy_text_file, "text/plain")}
    data = {"text": "Test format validation", "language": "en"}
    resp = api_client.post("/v1/voice/clone", files=files, data=data)
    assert resp.status_code == 400
    assert "Unsupported audio file format" in resp.json()["detail"]


def test_voice_clone_oversized_file_returns_413(api_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Verify uploading a file exceeding max size returns HTTP 413."""
    import voice_engine.api.routes.voice as voice_module

    # Mock MAX_UPLOAD_SIZE to small threshold (100 bytes)
    monkeypatch.setattr(voice_module, "MAX_UPLOAD_SIZE", 100)

    oversized_data = io.BytesIO(b"0" * 500)
    files = {"audio_file": ("big_sample.wav", oversized_data, "audio/wav")}
    data = {"text": "Test size limit", "language": "en"}
    resp = api_client.post("/v1/voice/clone", files=files, data=data)
    assert resp.status_code == 413
    assert "exceeds maximum allowed size" in resp.json()["detail"]


def test_tts_speech_streaming_client_disconnect_releases_lock(api_client: TestClient):
    """Verify stream terminates and releases lock when consumer reads partially."""
    payload = {
        "model": "voice-engine",
        "input": "Testing streaming disconnect with long sentence. Another sentence here.",
        "language": "en",
        "stream": True,
    }
    with api_client.stream("POST", "/v1/audio/speech", json=payload) as response:
        assert response.status_code == 200
        for chunk in response.iter_bytes():
            assert len(chunk) > 0
            break

    # Next request must succeed immediately without lock deadlock
    resp2 = api_client.post(
        "/v1/audio/speech",
        json={
            "model": "voice-engine",
            "input": "Next request after disconnect",
            "language": "en",
            "stream": False,
        },
    )
    assert resp2.status_code == 200
