"""Typed shapes of the messages the Voice Cloning service sends to clients."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class MetaMessage(TypedDict):
    """First stream message: how to interpret the audio that follows."""

    type: Literal["meta"]
    sample_rate: int
    channels: int
    format: Literal["pcm_s16le"]


class AudioMessage(TypedDict):
    """One stream message of audio: Base64 PCM16 little-endian, mono."""

    type: Literal["audio"]
    index: int
    chunk: str


class DoneMessage(TypedDict):
    """Last stream message on success, with engine and delivery metrics."""

    type: Literal["done"]
    total_chunks: int
    metrics: dict[str, Any]


class ErrorMessage(TypedDict):
    """Last stream message on failure."""

    type: Literal["error"]
    error_code: str
    message: str


class BatchResult(TypedDict):
    """The single result of a whole-file request."""

    status: Literal["success"]
    audio_base64: str
    format: Literal["wav"]
    sample_rate: int
    metrics: dict[str, Any]


StreamMessage = MetaMessage | AudioMessage | DoneMessage | ErrorMessage
Message = StreamMessage | BatchResult
