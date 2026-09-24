"""TTS synthesis routes including OpenAI-compatible /v1/audio/speech."""

from __future__ import annotations

import asyncio
import base64
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from voice_engine.api.schemas import (
    BatchItemResult,
    BatchTTSRequest,
    BatchTTSResponse,
    TTSRequest,
)
from voice_engine.core.audio import audio_to_wav_bytes
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import InferenceTimeoutError, VoiceEngineError
from voice_engine.core.recorder import save_generation_session

log = logging.getLogger("voice_engine.api.tts")
router = APIRouter(tags=["Text-to-Speech"])


def get_engine(request: Request) -> VoiceEngine:
    """Retrieve initialized VoiceEngine engine from app state."""
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="TTS engine is not yet initialized.")
    return engine


def get_inference_lock(request: Request) -> asyncio.Lock:
    """Retrieve shared inference lock from app state."""
    lock = getattr(request.app.state, "inference_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        request.app.state.inference_lock = lock
    return lock


async def _stream_pcm_generator(
    engine: VoiceEngine,
    req: TTSRequest,
    lock: asyncio.Lock,
    deadline: float,
) -> AsyncIterator[bytes]:
    """Yield raw PCM audio chunks in real-time via an async queue."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | None | Exception] = asyncio.Queue(maxsize=16)

    def _worker() -> None:
        try:
            for chunk in engine.synthesize_streaming(
                text=req.input,
                language=req.language,
                voice_description=req.voice if req.voice != "alloy" else None,
                cfg_value=req.cfg_value,
                timesteps=req.timesteps,
                seed=req.seed,
            ):
                asyncio.run_coroutine_threadsafe(queue.put(chunk), loop).result()
        except Exception as err:
            asyncio.run_coroutine_threadsafe(queue.put(err), loop).result()
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()

    async with lock:
        worker_future = loop.run_in_executor(None, _worker)
        try:
            while True:
                item = await asyncio.wait_for(queue.get(), timeout=deadline)
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
            await worker_future
        except TimeoutError as err:
            log.error("Streaming synthesis timed out after %fs", deadline)
            raise InferenceTimeoutError(f"Streaming inference timed out after {deadline}s") from err


@router.post("/v1/audio/speech")
async def create_speech(
    req: TTSRequest,
    engine: VoiceEngine = Depends(get_engine),
    lock: asyncio.Lock = Depends(get_inference_lock),
) -> Response:
    """OpenAI-compatible speech synthesis endpoint.

    Supports both whole-file WAV response and streaming raw PCM bytes (int16, 48kHz, mono).
    Protected by inference lock to prevent concurrent GPU/MPS memory corruption.
    """
    deadline = engine.config.request_timeout

    if req.stream:
        return StreamingResponse(
            _stream_pcm_generator(engine=engine, req=req, lock=lock, deadline=deadline),
            media_type="audio/pcm",
            headers={
                "Content-Type": "audio/pcm",
                "X-Audio-Sample-Rate": str(engine.sample_rate),
                "X-Audio-Channels": "1",
                "X-Audio-Format": "int16",
            },
        )

    async with lock:
        try:
            wav = await asyncio.wait_for(
                run_in_threadpool(
                    engine.synthesize,
                    text=req.input,
                    language=req.language,
                    voice_description=req.voice if req.voice != "alloy" else None,
                    cfg_value=req.cfg_value,
                    timesteps=req.timesteps,
                    seed=req.seed,
                    speed=req.speed,
                ),
                timeout=deadline,
            )
        except TimeoutError as err:
            log.error("TTS synthesis timed out after %fs", deadline)
            raise InferenceTimeoutError(f"Inference request timed out after {deadline}s") from err

    # Record output audio and input parameters
    try:
        save_generation_session(
            feature="tts",
            input_params=req.model_dump(),
            audio_data=wav,
            sample_rate=engine.sample_rate,
            metrics=engine.last_metrics,
        )
    except Exception as exc:
        log.warning("Failed to record TTS session: %s", exc)

    wav_bytes = audio_to_wav_bytes(wav, sample_rate=engine.sample_rate)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Type": "audio/wav",
            "Content-Disposition": "attachment; filename=speech.wav",
        },
    )


@router.post("/v1/batch", response_model=BatchTTSResponse)
async def batch_speech(
    req: BatchTTSRequest,
    engine: VoiceEngine = Depends(get_engine),
    lock: asyncio.Lock = Depends(get_inference_lock),
) -> BatchTTSResponse:
    """Batch synthesis of multiple texts into audio files."""
    results: list[BatchItemResult] = []
    successful = 0

    async with lock:
        for idx, text in enumerate(req.texts):
            try:
                wav = await run_in_threadpool(
                    engine.synthesize,
                    text=text,
                    language=req.language,
                    voice_description=req.voice_description,
                    cfg_value=req.cfg_value,
                    timesteps=req.timesteps,
                )
                wav_bytes = audio_to_wav_bytes(wav, sample_rate=engine.sample_rate)
                encoded = base64.b64encode(wav_bytes).decode("ascii")
                results.append(
                    BatchItemResult(
                        index=idx,
                        text=text,
                        status="success",
                        audio_base64=encoded,
                    )
                )
                successful += 1
            except (VoiceEngineError, RuntimeError, ValueError) as exc:
                log.warning("Batch item %d failed: %s", idx, exc)
                results.append(
                    BatchItemResult(
                        index=idx,
                        text=text,
                        status="error",
                        error=str(exc),
                    )
                )

    return BatchTTSResponse(
        total=len(req.texts),
        successful=successful,
        results=results,
    )
