"""Voice Cloning service: one request in, stream messages or a whole WAV out.

Platform-neutral. A deployment adapter (a serverless handler, an HTTP endpoint) builds one
CloneService per process after the engine is loaded and passes each request to ``handle``.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from voice_engine.core.audio import audio_to_wav_bytes
from voice_engine.core.config import Settings, get_settings
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.stream_stats import StreamStats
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
from voice_engine.serving.pcm_stream import PcmProducer
from voice_engine.serving.ref_audio import RefAudioCache
from voice_engine.serving.request import CloneRequest, RequestLimits, parse_clone_request

log = logging.getLogger(__name__)

MAX_BATCH_OUTPUT_B64_BYTES = 8 * 1024 * 1024
MONO = 1


def error_message(err: ServingError) -> ErrorMessage:
    """Return the stream message that reports ``err`` to the client."""
    return {"type": "error", "error_code": err.code, "message": err.message}


class CloneService:
    """Validates requests, prepares reference audio and runs the engine for Voice Cloning.

    Streaming yields ``meta``, then ``audio`` messages (Base64 PCM16), then ``done``; a failure
    yields an ``error`` message and raises ServingError. Whole-file requests yield one result.
    """

    def __init__(
        self,
        engine: VoiceEngine,
        limits: RequestLimits | None = None,
        ref_cache: RefAudioCache | None = None,
        gpu: GpuHealth | None = None,
        on_unhealthy: Callable[[], None] | None = None,
    ) -> None:
        self._engine = engine
        self._limits = limits or RequestLimits()
        self._ref_cache = ref_cache or RefAudioCache(sample_rate=engine.sample_rate)
        self._gpu = gpu or GpuHealth()
        self._on_unhealthy = on_unhealthy

    @classmethod
    def from_settings(
        cls,
        engine: VoiceEngine,
        settings: Settings | None = None,
        cache_dir: Path | None = None,
        on_unhealthy: Callable[[], None] | None = None,
    ) -> CloneService:
        """Build a service using the text limits and cache size from ``settings``."""
        cfg = settings or get_settings()
        return cls(
            engine,
            limits=RequestLimits(
                max_text_chars_stream=cfg.max_text_chars_stream,
                max_text_chars_batch=cfg.max_text_chars_batch,
            ),
            ref_cache=RefAudioCache(
                sample_rate=engine.sample_rate,
                max_entries=cfg.ref_cache_max,
                cache_dir=cache_dir,
            ),
            on_unhealthy=on_unhealthy,
        )

    @property
    def needs_restart(self) -> bool:
        """True when the GPU did not recover from an OOM and the process should be replaced."""
        return self._gpu.needs_restart

    def handle(self, payload: Any) -> Iterator[Message]:
        """Run one request end to end, translating every failure into ServingError.

        With ``stream`` true, a failure first yields an ``error`` message so a client reading
        the stream learns why it ended, then raises.
        """
        self._ensure_healthy()
        stream = False
        context = "unparsed request"
        try:
            req = parse_clone_request(payload, self._limits)
            stream = req.stream
            context = (
                f"{'stream' if stream else 'whole-file'} request "
                f"({len(req.text)} chars, language={req.language})"
            )
            if stream:
                yield from self.stream(req)
            else:
                yield self.batch(req)
        except ServingError as err:
            if stream:
                yield error_message(err)
            raise
        except Exception as exc:
            failure = self._translate_failure(exc, context)
            if stream:
                yield error_message(failure)
            raise failure from None

    def stream(self, req: CloneRequest) -> Iterator[StreamMessage]:
        """Yield meta, audio and done messages for a streaming request.

        The engine runs on its own thread, so time spent delivering a message (while this
        generator is suspended) never pauses generation. Closing the generator cancels it.
        """
        cancel_event = threading.Event()
        producer: PcmProducer | None = None
        try:
            cache_key, ref_path = self._ref_cache.get(req.ref_audio_base64, req.prompt_text)
            sr = self._engine.sample_rate
            meta: MetaMessage = {"type": "meta", "sample_rate": sr, "channels": MONO, "format": "pcm_s16le"}
            yield meta

            producer = PcmProducer(
                self._engine.synthesize_streaming(
                    text=req.text,
                    language=req.language,
                    reference_wav=ref_path,
                    prompt_text=req.prompt_text,
                    voice_id=cache_key,
                    cfg_value=req.cfg_value,
                    timesteps=req.timesteps,
                    seed=req.seed,
                    cancel_event=cancel_event,
                )
            )
            transport = StreamStats(time.perf_counter(), sr)
            send_seconds = 0.0
            total_chunks = 0
            producer.start()

            for pcm in producer.batches():
                send_start = time.perf_counter()
                audio: AudioMessage = {
                    "type": "audio",
                    "index": total_chunks,
                    "chunk": base64.b64encode(pcm).decode("ascii"),
                }
                yield audio
                # Resumed once the adapter has delivered the message
                sent_at = time.perf_counter()
                send_seconds += sent_at - send_start
                transport.add_delivery(sent_at, len(pcm))
                total_chunks += 1

            if total_chunks == 0:
                raise ServingError("INFERENCE_ERROR", "Engine produced no audio chunks for this request")

            done: DoneMessage = {
                "type": "done",
                "total_chunks": total_chunks,
                "metrics": {
                    **self._engine.last_metrics,
                    "transport": {"upload_seconds": round(send_seconds, 3), **transport.summary()},
                },
            }
            yield done
        finally:
            cancel_event.set()
            if producer is not None:
                producer.join()

    def batch(self, req: CloneRequest) -> BatchResult:
        """Synthesize the whole text and return it as a Base64 WAV result."""
        cache_key, ref_path = self._ref_cache.get(req.ref_audio_base64, req.prompt_text)
        audio = self._engine.synthesize(
            text=req.text,
            language=req.language,
            reference_wav=ref_path,
            prompt_text=req.prompt_text,
            voice_id=cache_key,
            cfg_value=req.cfg_value,
            timesteps=req.timesteps,
            seed=req.seed,
            speed=req.speed,
        )
        sr = self._engine.sample_rate
        b64_audio = base64.b64encode(audio_to_wav_bytes(audio, sample_rate=sr)).decode("ascii")
        if len(b64_audio) > MAX_BATCH_OUTPUT_B64_BYTES:
            raise ServingError(
                "TEXT_TOO_LONG_FOR_BATCH",
                f"Generated audio size ({len(b64_audio)} bytes) exceeds safe payload limit of 8MB. "
                "Please use stream=true.",
            )
        return {
            "status": "success",
            "audio_base64": b64_audio,
            "format": "wav",
            "sample_rate": sr,
            "metrics": self._engine.last_metrics,
        }

    def _ensure_healthy(self) -> None:
        self._gpu.recover()
        if not self._gpu.needs_restart:
            return
        log.error("GPU did not recover after an OOM; asking the platform to replace this process")
        if self._on_unhealthy is not None:
            self._on_unhealthy()
        raise ServingError("CUDA_OOM", "GPU did not recover from an out-of-memory error")

    def _translate_failure(self, exc: Exception, context: str) -> ServingError:
        if is_oom_error(exc):
            log.error("Out of GPU memory during %s; cleanup scheduled for the next request", context)
            self._gpu.mark_oom()
            return ServingError("CUDA_OOM", "Out of GPU memory")
        log.exception("Unexpected error during audio synthesis for %s", context)
        return ServingError("INFERENCE_ERROR", "Internal error during audio synthesis")
