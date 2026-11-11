"""Platform-neutral Voice Cloning service shared by deployment adapters."""

from voice_engine.serving.errors import ServingError
from voice_engine.serving.gpu import GpuHealth, is_oom_error
from voice_engine.serving.messages import (
    AudioMessage,
    BatchResult,
    DoneMessage,
    ErrorMessage,
    Message,
    MetaMessage,
    StreamMessage,
)
from voice_engine.serving.pcm_stream import PcmProducer, encode_pcm16, to_pcm16_bytes
from voice_engine.serving.ref_audio import RefAudioCache, make_cache_key, normalize_ref_audio
from voice_engine.serving.request import CloneRequest, RequestLimits, parse_clone_request
from voice_engine.serving.service import CloneService, error_message

__all__ = [
    "AudioMessage",
    "BatchResult",
    "CloneRequest",
    "CloneService",
    "DoneMessage",
    "ErrorMessage",
    "GpuHealth",
    "Message",
    "MetaMessage",
    "PcmProducer",
    "RefAudioCache",
    "RequestLimits",
    "ServingError",
    "StreamMessage",
    "encode_pcm16",
    "error_message",
    "is_oom_error",
    "make_cache_key",
    "normalize_ref_audio",
    "parse_clone_request",
    "to_pcm16_bytes",
]
