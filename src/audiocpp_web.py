"""HTTP layer of the audio.cpp experiment: ``POST /clone`` in front of a local audiocpp_server.

It speaks the streaming half of the ``modal_web`` API (NDJSON ``meta``, ``audio``, ``done`` or
``error`` lines), so the eval harness can run the same suite on both apps. The text goes to
audio.cpp in one piece: this measures the runtime itself, without the block chunking and anchor
chaining of ``voice_engine``.

This module imports neither Modal nor voice_engine (and so no PyTorch).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import logging
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger("audiocpp_web")

MODEL_ID = "voxcpm2"
SAMPLE_RATE = 48000  # AudioVAE V2 output; audio.cpp's PCM events do not carry the rate
REF_SAMPLE_RATE = 16000  # AudioVAE V2 encoder input
MAX_REF_AUDIO_B64_BYTES = 6 * 1024 * 1024
FFMPEG_TIMEOUT_SECONDS = 10.0
MAX_PATCHES = 1000  # 160 s of audio: stops a runaway generation before it gets expensive
READ_TIMEOUT_SECONDS = 300.0
NDJSON_MEDIA_TYPE = "application/x-ndjson"
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class RequestError(Exception):
    """A request the client has to fix; reported as HTTP 400."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class CloneRequest(BaseModel):
    """The fields of the main API that audio.cpp can honour. Unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=1500)
    ref_audio_base64: str = Field(min_length=1, max_length=MAX_REF_AUDIO_B64_BYTES)
    prompt_text: str | None = None
    language: str = "auto"  # Accepted for compatibility; the model detects the language itself
    stream: bool = True
    timesteps: int = Field(default=10, ge=1, le=50)
    cfg_value: float = Field(default=2.0, ge=0.0, le=10.0)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


def speech_payload(request: CloneRequest, ref_path: Path) -> dict[str, Any]:
    """Translate a clone request into the body of audiocpp_server's ``/v1/audio/speech``."""
    options: dict[str, Any] = {
        "retry_badcase": False,  # Required for streaming
        "num_inference_steps": request.timesteps,
        "guidance_scale": request.cfg_value,
        "max_tokens": MAX_PATCHES,
    }
    payload: dict[str, Any] = {
        "model": MODEL_ID,
        "input": request.text.strip(),
        "voice_ref": {"type": "path", "path": str(ref_path)},
        "response_format": "pcm",
        "stream_format": "sse",
        "options": options,
    }
    if request.seed is not None:
        payload["seed"] = request.seed
    if request.prompt_text:
        payload["reference_text"] = request.prompt_text
        options["ultimate_clone"] = True
    return payload


async def normalize_ref(ref_audio_base64: str, directory: Path) -> Path:
    """Decode a clip to a mono WAV named after its content, so repeated voices are reused."""
    key = hashlib.sha256(ref_audio_base64.encode()).hexdigest()[:32]
    dest = directory / f"ref_{key}.wav"
    if dest.exists():
        return dest
    try:
        raw = base64.b64decode(ref_audio_base64, validate=True)
    except (binascii.Error, ValueError) as err:
        raise RequestError("REF_AUDIO_INVALID_BASE64", "Invalid reference audio Base64") from err

    partial = dest.with_suffix(".part")
    process = await asyncio.create_subprocess_exec(
        *("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0"),
        *("-ac", "1", "-ar", str(REF_SAMPLE_RATE), "-f", "wav", str(partial)),
        stdin=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(process.communicate(raw), FFMPEG_TIMEOUT_SECONDS)
    except TimeoutError as err:
        process.kill()
        await process.wait()
        raise RequestError("REF_AUDIO_UNREADABLE", "ffmpeg timed out on the reference audio") from err
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="ignore").strip()
        raise RequestError("REF_AUDIO_UNREADABLE", f"ffmpeg could not read the reference audio: {detail}")
    partial.replace(dest)
    return dest


def _error(code: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error_code": code, "message": message}


def _line(message: dict[str, Any]) -> bytes:
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


async def _ndjson(upstream: httpx.Response, started: float, runtime: dict[str, Any]) -> AsyncIterator[bytes]:
    """Turn audiocpp_server's SSE events into the NDJSON lines of the main API."""
    yield _line({"type": "meta", "sample_rate": SAMPLE_RATE, "channels": 1, "format": "pcm_s16le"})
    chunks = 0
    samples = 0
    first_audio_s: float | None = None
    try:
        async for line in upstream.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            kind = event.get("type")
            if kind == "speech.audio.delta":
                if first_audio_s is None:
                    first_audio_s = time.perf_counter() - started
                samples += len(base64.b64decode(event["audio"])) // 2
                yield _line({"type": "audio", "index": chunks, "chunk": event["audio"]})
                chunks += 1
            elif kind == "error":
                message = (event.get("error") or {}).get("message", "unknown error")
                yield _line(_error("INFERENCE_ERROR", message))
                return
            elif kind == "speech.audio.done":
                elapsed = time.perf_counter() - started
                audio_s = samples / SAMPLE_RATE
                metrics = {
                    "total_time_seconds": round(elapsed, 3),
                    "time_to_first_chunk_seconds": round(first_audio_s or elapsed, 3),
                    "audio_duration_seconds": round(audio_s, 3),
                    "real_time_factor": round(elapsed / max(audio_s, 0.001), 3),
                    "runtime": runtime,
                }
                yield _line({"type": "done", "total_chunks": chunks, "metrics": metrics})
                return
        yield _line(_error("INFERENCE_ERROR", "audio.cpp ended the stream without a done event"))
    except httpx.HTTPError as exc:
        log.error("audio.cpp stream failed: %s", type(exc).__name__)
        yield _line(_error("INFERENCE_ERROR", f"audio.cpp stream failed: {type(exc).__name__}"))
    finally:
        # Also runs when the client disconnects: closing the stream stops the synthesis
        await upstream.aclose()


def create_web_app(
    server_url: str,
    runtime: dict[str, Any],
    transport: httpx.AsyncBaseTransport | None = None,
    ref_dir: Path | None = None,
) -> FastAPI:
    """Build the API in front of the audiocpp_server at ``server_url``."""
    app = FastAPI(title="Voice Cloning (audio.cpp experiment)")
    refs = ref_dir or Path(tempfile.mkdtemp(prefix="refs_"))
    client = httpx.AsyncClient(
        base_url=server_url, timeout=httpx.Timeout(READ_TIMEOUT_SECONDS, connect=5.0), transport=transport
    )

    @app.get("/health")
    async def health() -> JSONResponse:
        try:
            response = await client.get("/health")
            response.raise_for_status()
        except httpx.HTTPError:
            return JSONResponse({"status": "unhealthy", "runtime": runtime}, status_code=503)
        return JSONResponse({"status": "ok", "runtime": {**runtime, "audiocpp": response.json()}})

    @app.post("/clone")
    async def clone(request: CloneRequest):
        started = time.perf_counter()
        if not request.stream:
            error = _error("INVALID_INPUT", "The audio.cpp experiment only supports stream=true")
            return JSONResponse(error, status_code=400)
        try:
            ref_path = await normalize_ref(request.ref_audio_base64, refs)
        except RequestError as err:
            return JSONResponse(_error(err.code, str(err)), status_code=400)

        upstream_request = client.build_request(
            "POST", "/v1/audio/speech", json=speech_payload(request, ref_path)
        )
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.HTTPError as exc:
            error = _error("INFERENCE_ERROR", f"audio.cpp is not reachable: {type(exc).__name__}")
            return JSONResponse(error, status_code=500)
        if upstream.status_code != 200:
            body = (await upstream.aread()).decode("utf-8", errors="replace")[:500]
            await upstream.aclose()
            error = _error("INFERENCE_ERROR", f"audio.cpp answered HTTP {upstream.status_code}: {body}")
            return JSONResponse(error, status_code=500)
        return StreamingResponse(
            _ndjson(upstream, started, runtime), media_type=NDJSON_MEDIA_TYPE, headers=STREAM_HEADERS
        )

    return app
