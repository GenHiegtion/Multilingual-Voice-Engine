"""Voice Design and Voice Cloning routes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from voice_engine.api.schemas import VoiceDesignRequest
from voice_engine.core.audio import audio_to_wav_bytes
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import InferenceTimeoutError
from voice_engine.core.recorder import save_generation_session

log = logging.getLogger("voice_engine.api.voice")
router = APIRouter(prefix="/v1/voice", tags=["Voice Design & Cloning"])


MAX_UPLOAD_SIZE = 25 * 1024 * 1024  # 25 MB
ALLOWED_AUDIO_SUFFIXES = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".pcm"}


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


@router.post("/design")
async def voice_design(
    req: VoiceDesignRequest,
    engine: VoiceEngine = Depends(get_engine),
    lock: asyncio.Lock = Depends(get_inference_lock),
) -> Response:
    """Synthesize speech using natural language Voice Design description."""
    deadline = engine.config.request_timeout

    if req.stream:

        async def _stream_design_gen() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[bytes | None | Exception] = asyncio.Queue(maxsize=16)

            def _worker() -> None:
                try:
                    for chunk in engine.synthesize_streaming(
                        text=req.text,
                        language=req.language,
                        voice_description=req.voice_description,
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
                    log.error("Voice design streaming timed out after %fs", deadline)
                    raise InferenceTimeoutError(
                        f"Streaming voice design timed out after {deadline}s"
                    ) from err

        return StreamingResponse(
            _stream_design_gen(),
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
                    text=req.text,
                    language=req.language,
                    voice_description=req.voice_description,
                    cfg_value=req.cfg_value,
                    timesteps=req.timesteps,
                    seed=req.seed,
                    speed=req.speed,
                ),
                timeout=deadline,
            )
        except TimeoutError as err:
            log.error("Voice design synthesis timed out after %fs", deadline)
            raise InferenceTimeoutError(f"Inference request timed out after {deadline}s") from err

    try:
        save_generation_session(
            feature="voice_design",
            input_params=req.model_dump(),
            audio_data=wav,
            sample_rate=engine.sample_rate,
            metrics=engine.last_metrics,
        )
    except Exception as exc:
        log.warning("Failed to record Voice Design session: %s", exc)

    wav_bytes = audio_to_wav_bytes(wav, sample_rate=engine.sample_rate)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Type": "audio/wav",
            "Content-Disposition": "attachment; filename=design_output.wav",
        },
    )


@router.post("/clone")
async def voice_clone(
    audio_file: UploadFile = File(..., description="Reference audio file (WAV format recommended)"),
    text: str = Form(..., description="Text content to speak"),
    language: str = Form("auto", description="Language code"),
    prompt_text: str | None = Form(
        None,
        description="Transcript of the reference audio (enables Ultimate Cloning)",
    ),
    voice_description: str | None = Form(None, description="Optional style or emotion modifier"),
    speed: float = Form(1.0, description="Speech rate speed modifier"),
    cfg_value: float = Form(2.0, description="CFG strength"),
    timesteps: int = Form(10, description="Diffusion timesteps"),
    seed: int | None = Form(None, description="Optional seed"),
    stream: bool = Form(False, description="Whether to stream raw PCM audio chunks"),
    engine: VoiceEngine = Depends(get_engine),
    lock: asyncio.Lock = Depends(get_inference_lock),
) -> Response:
    """Synthesize speech using Voice Cloning from uploaded reference audio."""
    deadline = engine.config.request_timeout

    # Validate file extension
    temp_suffix = os.path.splitext(audio_file.filename or "ref.wav")[1].lower() or ".wav"
    if temp_suffix not in ALLOWED_AUDIO_SUFFIXES:
        valid_formats = ", ".join(sorted(ALLOWED_AUDIO_SUFFIXES))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio file format '{temp_suffix}'. Allowed formats: {valid_formats}",
        )

    # Stream uploaded file in chunks with max size validation to prevent OOM/DoS
    total_bytes = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=temp_suffix) as tmp_ref:
        tmp_path = tmp_ref.name
        try:
            while True:
                chunk = await audio_file.read(1024 * 1024)  # 1MB chunk
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"Uploaded audio file exceeds maximum allowed size of "
                            f"{MAX_UPLOAD_SIZE // (1024 * 1024)}MB."
                        ),
                    )
                tmp_ref.write(chunk)
        except Exception:
            tmp_ref.close()
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise

    if stream:

        async def _stream_clone_gen() -> AsyncIterator[bytes]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[bytes | None | Exception] = asyncio.Queue(maxsize=16)

            def _worker() -> None:
                try:
                    for chunk in engine.synthesize_streaming(
                        text=text,
                        language=language,
                        voice_description=voice_description,
                        reference_wav=tmp_path if prompt_text is None else None,
                        prompt_wav=tmp_path if prompt_text is not None else None,
                        prompt_text=prompt_text,
                        cfg_value=cfg_value,
                        timesteps=timesteps,
                        seed=seed,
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
                    log.error("Voice clone streaming timed out after %fs", deadline)
                    raise InferenceTimeoutError(f"Streaming voice clone timed out after {deadline}s") from err
                finally:
                    with contextlib.suppress(OSError):
                        os.unlink(tmp_path)

        return StreamingResponse(
            _stream_clone_gen(),
            media_type="audio/pcm",
            headers={
                "Content-Type": "audio/pcm",
                "X-Audio-Sample-Rate": str(engine.sample_rate),
                "X-Audio-Channels": "1",
                "X-Audio-Format": "int16",
            },
        )

    try:
        async with lock:
            wav = await asyncio.wait_for(
                run_in_threadpool(
                    engine.synthesize,
                    text=text,
                    language=language,
                    voice_description=voice_description,
                    reference_wav=tmp_path if prompt_text is None else None,
                    prompt_wav=tmp_path if prompt_text is not None else None,
                    prompt_text=prompt_text,
                    cfg_value=cfg_value,
                    timesteps=timesteps,
                    seed=seed,
                    speed=speed,
                ),
                timeout=deadline,
            )
    except TimeoutError as err:
        log.error("Voice clone synthesis timed out after %fs", deadline)
        raise InferenceTimeoutError(f"Inference request timed out after {deadline}s") from err
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)

    feature = "ultimate_clone" if prompt_text is not None else "voice_clone"
    try:
        save_generation_session(
            feature=feature,
            input_params={
                "text": text,
                "language": language,
                "voice_description": voice_description,
                "audio_filename": audio_file.filename,
                "prompt_text": prompt_text,
                "speed": speed,
                "cfg_value": cfg_value,
                "timesteps": timesteps,
                "seed": seed,
            },
            audio_data=wav,
            sample_rate=engine.sample_rate,
            metrics=engine.last_metrics,
        )
    except Exception as exc:
        log.warning("Failed to record %s session: %s", feature, exc)

    wav_bytes = audio_to_wav_bytes(wav, sample_rate=engine.sample_rate)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Content-Type": "audio/wav",
            "Content-Disposition": "attachment; filename=clone_output.wav",
        },
    )
