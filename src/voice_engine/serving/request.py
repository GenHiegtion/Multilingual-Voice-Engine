"""Validation of Voice Cloning service requests into a typed CloneRequest."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from voice_engine.serving.errors import ServingError

ALLOWED_FIELDS = frozenset(
    {
        "text",
        "ref_audio_base64",
        "prompt_text",
        "stream",
        "language",
        "speed",
        "timesteps",
        "cfg_value",
        "seed",
    }
)

# Fields from older request versions, rejected with a message explaining the replacement
_RETIRED_FIELDS = MappingProxyType(
    {
        "action": "Parameter 'action' is deprecated. All requests default to Voice Cloning.",
        "voice_description": "Parameter 'voice_description' is not supported in Voice Cloning mode.",
        "ref_audio_url": (
            "Parameter 'ref_audio_url' is not supported. Please send audio via 'ref_audio_base64'."
        ),
    }
)

DEFAULT_TIMESTEPS = 10
DEFAULT_CFG_VALUE = 2.0


@dataclass(frozen=True)
class RequestLimits:
    """Maximum text length per request mode."""

    max_text_chars_stream: int = 1500
    max_text_chars_batch: int = 500


@dataclass(frozen=True)
class CloneRequest:
    """A validated Voice Cloning request."""

    text: str
    ref_audio_base64: str
    prompt_text: str | None = None
    stream: bool = True
    language: str = "auto"
    speed: float = 1.0
    timesteps: int = DEFAULT_TIMESTEPS
    cfg_value: float = DEFAULT_CFG_VALUE
    seed: int | None = None


def _number(payload: dict[str, Any], key: str, default: Any, cast: Callable[[Any], Any]) -> Any:
    """Read an optional numeric field, rejecting values that are not numbers."""
    value = payload.get(key, default)
    if isinstance(value, bool):
        raise ServingError("INVALID_PARAM", f"Parameter '{key}' must be a number")
    try:
        return cast(value)
    except (TypeError, ValueError) as err:
        raise ServingError("INVALID_PARAM", f"Parameter '{key}' must be a number") from err


def _check_fields(payload: dict[str, Any]) -> None:
    for key in payload:
        if key in _RETIRED_FIELDS:
            raise ServingError("INVALID_PARAM", _RETIRED_FIELDS[key])
        if key not in ALLOWED_FIELDS:
            raise ServingError("INVALID_PARAM", f"Unsupported parameter: '{key}'")


def _required_text(payload: dict[str, Any]) -> str:
    if "text" not in payload:
        raise ServingError("INVALID_PARAM", "Missing required parameter 'text'")
    if not isinstance(payload["text"], str):
        raise ServingError("INVALID_PARAM", "Parameter 'text' must be a string")
    text = payload["text"].strip()
    if not text:
        raise ServingError("INVALID_PARAM", "Parameter 'text' cannot be empty")
    return text


def _required_ref_audio(payload: dict[str, Any]) -> str:
    if "ref_audio_base64" not in payload:
        raise ServingError("INVALID_PARAM", "Missing required parameter 'ref_audio_base64'")
    ref = payload["ref_audio_base64"]
    if not isinstance(ref, str) or not ref.strip():
        raise ServingError(
            "INVALID_PARAM",
            "Parameter 'ref_audio_base64' must be a valid non-empty Base64 string",
        )
    return ref.strip()


def _check_length(text: str, stream: bool, limits: RequestLimits) -> None:
    if stream and len(text) > limits.max_text_chars_stream:
        raise ServingError(
            "TEXT_TOO_LONG",
            f"Streaming text ({len(text)} chars) exceeds limit of {limits.max_text_chars_stream} chars",
        )
    if not stream and len(text) > limits.max_text_chars_batch:
        raise ServingError(
            "TEXT_TOO_LONG_FOR_BATCH",
            f"Batch text length ({len(text)} characters) exceeds limit of "
            f"{limits.max_text_chars_batch} characters. Please use stream=true for longer texts.",
        )


def parse_clone_request(payload: Any, limits: RequestLimits | None = None) -> CloneRequest:
    """Validate a raw request object and return a CloneRequest, or raise ServingError."""
    limits = limits or RequestLimits()
    if not isinstance(payload, dict):
        raise ServingError("INVALID_PARAM", "input must be an object (dictionary)")

    _check_fields(payload)
    text = _required_text(payload)
    ref_audio_base64 = _required_ref_audio(payload)

    stream = payload.get("stream", True)
    if not isinstance(stream, bool):
        raise ServingError("INVALID_PARAM", "Parameter 'stream' must be a boolean (true/false)")
    _check_length(text, stream, limits)

    speed = _number(payload, "speed", 1.0, float)
    if stream and speed != 1.0:
        raise ServingError("INVALID_PARAM", "Parameter 'speed' is only supported when stream=false")

    prompt_text = payload.get("prompt_text")
    if prompt_text is not None and not isinstance(prompt_text, str):
        raise ServingError("INVALID_PARAM", "Parameter 'prompt_text' must be a string")
    prompt_text = (prompt_text or "").strip() or None

    seed = payload.get("seed")
    return CloneRequest(
        text=text,
        ref_audio_base64=ref_audio_base64,
        prompt_text=prompt_text,
        stream=stream,
        language=str(payload.get("language", "auto")).strip().lower(),
        speed=speed,
        timesteps=_number(payload, "timesteps", DEFAULT_TIMESTEPS, int),
        cfg_value=_number(payload, "cfg_value", DEFAULT_CFG_VALUE, float),
        seed=None if seed is None else _number(payload, "seed", None, int),
    )
