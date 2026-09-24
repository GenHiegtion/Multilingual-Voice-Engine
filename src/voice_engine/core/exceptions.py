"""Custom exception classes for Voice-Engine."""

from __future__ import annotations


class VoiceEngineError(Exception):
    """Base exception for all Voice-Engine errors."""


class UnsupportedLanguageError(VoiceEngineError, ValueError):
    """Raised when an unsupported language code is provided."""


class AudioTooLongError(VoiceEngineError, ValueError):
    """Raised when the text input exceeds the allowed maximum duration/length."""


class InferenceTimeoutError(VoiceEngineError, TimeoutError):
    """Raised when audio synthesis exceeds the configured timeout threshold."""


class MPSRuntimeError(VoiceEngineError, RuntimeError):
    """Raised when an unrecoverable MPS runtime error occurs during inference."""


class ModelNotFoundError(VoiceEngineError, FileNotFoundError):
    """Raised when specified local model path does not exist."""
