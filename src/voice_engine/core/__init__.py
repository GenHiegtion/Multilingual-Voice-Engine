"""Core engine, device handling, and configuration for Voice-Engine."""

from voice_engine.core.audio import (
    audio_to_pcm_bytes,
    audio_to_wav_bytes,
    save_audio,
)
from voice_engine.core.audio_joiner import (
    AudioJoinerStream,
    apply_micro_fade,
    join_blocks,
    trim_silence,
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
from voice_engine.core.text import (
    Chunk,
    LangRules,
    StreamingChunker,
    estimate_sec,
    split_text,
)
from voice_engine.core.voxcpm_adapter import PromptCacheLRU, VoxCPMAdapter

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
    "save_audio",
    "VoiceEngineError",
    "UnsupportedLanguageError",
    "AudioTooLongError",
    "InferenceTimeoutError",
    "MPSRuntimeError",
    "ModelNotFoundError",
    "WarmupError",
    "PromptCacheLRU",
    "VoxCPMAdapter",
    "Chunk",
    "LangRules",
    "StreamingChunker",
    "estimate_sec",
    "split_text",
    "AudioJoinerStream",
    "join_blocks",
    "trim_silence",
    "apply_micro_fade",
]
