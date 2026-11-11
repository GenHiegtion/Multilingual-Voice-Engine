"""Voice-Engine: Multilingual Text-to-Speech system powered by VoxCPM2."""

from __future__ import annotations

from voice_engine.core.audio import (
    audio_to_pcm_bytes,
    audio_to_wav_bytes,
)
from voice_engine.core.config import (
    SUPPORTED_LANGUAGES,
    Settings,
    get_settings,
    normalize_language,
    resolve_model_path,
    validate_language,
)
from voice_engine.core.device import (
    resolve_device,
    resolve_optimize,
    safe_inference,
)
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import (
    AudioTooLongError,
    InferenceTimeoutError,
    ModelNotFoundError,
    MPSRuntimeError,
    UnsupportedLanguageError,
    VoiceEngineError,
    WarmupError,
)
from voice_engine.core.logging import setup_logging

__version__ = "0.1.0"

__all__ = [
    "VoiceEngine",
    "setup_logging",
    "Settings",
    "get_settings",
    "resolve_model_path",
    "SUPPORTED_LANGUAGES",
    "normalize_language",
    "validate_language",
    "resolve_device",
    "resolve_optimize",
    "safe_inference",
    "audio_to_pcm_bytes",
    "audio_to_wav_bytes",
    "VoiceEngineError",
    "UnsupportedLanguageError",
    "AudioTooLongError",
    "InferenceTimeoutError",
    "MPSRuntimeError",
    "ModelNotFoundError",
    "WarmupError",
    "__version__",
]
