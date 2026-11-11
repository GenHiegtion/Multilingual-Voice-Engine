"""Tests for Voice Cloning request validation."""

from __future__ import annotations

from typing import Any

import pytest

from voice_engine.serving.errors import ServingError
from voice_engine.serving.request import RequestLimits, parse_clone_request


def test_parse_clone_request_stream_payload_returns_normalized_fields() -> None:
    req = parse_clone_request(
        {
            "text": " Hello world ",
            "ref_audio_base64": " abc ",
            "stream": True,
            "language": "VI",
            "timesteps": 15,
            "cfg_value": 2.5,
            "seed": 42,
        }
    )
    assert req.text == "Hello world"
    assert req.ref_audio_base64 == "abc"
    assert req.stream is True
    assert req.language == "vi"
    assert (req.timesteps, req.cfg_value, req.seed) == (15, 2.5, 42)


def test_parse_clone_request_minimal_payload_uses_defaults() -> None:
    req = parse_clone_request({"text": "Hi", "ref_audio_base64": "abc"})
    assert req.stream is True
    assert req.language == "auto"
    assert (req.timesteps, req.cfg_value, req.seed, req.speed) == (10, 2.0, None, 1.0)
    assert req.prompt_text is None


def test_parse_clone_request_batch_payload_keeps_speed() -> None:
    req = parse_clone_request({"text": "Batch", "ref_audio_base64": "abc", "stream": False, "speed": 1.25})
    assert req.stream is False
    assert req.speed == 1.25


def test_parse_clone_request_blank_prompt_text_becomes_none() -> None:
    req = parse_clone_request({"text": "Hi", "ref_audio_base64": "abc", "prompt_text": "   "})
    assert req.prompt_text is None


@pytest.mark.parametrize(
    "payload,code",
    [
        (None, "INVALID_PARAM"),
        ([], "INVALID_PARAM"),
        ({"text": "A"}, "INVALID_PARAM"),
        ({"ref_audio_base64": "abc"}, "INVALID_PARAM"),
        ({"text": "  ", "ref_audio_base64": "abc"}, "INVALID_PARAM"),
        ({"text": 5, "ref_audio_base64": "abc"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": ""}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "action": "clone"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "voice_description": "v"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "ref_audio_url": "http"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "unknown": 1}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "stream": "true"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "stream": True, "speed": 1.2}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "prompt_text": 3}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "timesteps": "many"}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "cfg_value": True}, "INVALID_PARAM"),
        ({"text": "A", "ref_audio_base64": "abc", "seed": [1]}, "INVALID_PARAM"),
        ({"text": "A" * 1501, "ref_audio_base64": "abc", "stream": True}, "TEXT_TOO_LONG"),
        ({"text": "A" * 501, "ref_audio_base64": "abc", "stream": False}, "TEXT_TOO_LONG_FOR_BATCH"),
    ],
)
def test_parse_clone_request_invalid_payload_raises_error_code(payload: Any, code: str) -> None:
    with pytest.raises(ServingError) as exc_info:
        parse_clone_request(payload)
    assert exc_info.value.code == code


def test_parse_clone_request_custom_limits_are_enforced() -> None:
    limits = RequestLimits(max_text_chars_stream=5, max_text_chars_batch=3)
    assert parse_clone_request({"text": "12345", "ref_audio_base64": "abc"}, limits).text == "12345"
    with pytest.raises(ServingError, match="TEXT_TOO_LONG"):
        parse_clone_request({"text": "123456", "ref_audio_base64": "abc"}, limits)
    with pytest.raises(ServingError, match="TEXT_TOO_LONG_FOR_BATCH"):
        parse_clone_request({"text": "1234", "ref_audio_base64": "abc", "stream": False}, limits)
