"""Runpod Serverless Worker Handler for Voice Chat Voice Cloning.

Provides real-time streaming audio generation and batch synthesis conditioned
on reference voice samples, with 2-tier caching, comprehensive validation,
and GPU OOM recovery mechanisms.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import gc
import hashlib
import logging
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import runpod
import soundfile as sf
import torch

from voice_engine.core.audio import audio_to_wav_bytes
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.stream_stats import StreamStats

# Ensure src/ is on sys.path if invoked directly
_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# ==============================================================================
# Logging Configuration
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("runpod_handler")

# ==============================================================================
# Constants & Configuration
# ==============================================================================
REF_CACHE_MAX = int(os.getenv("REF_CACHE_MAX", "32"))
MAX_TEXT_CHARS_STREAM = int(os.getenv("MAX_TEXT_CHARS_STREAM", "1500"))
MAX_TEXT_CHARS_BATCH = int(os.getenv("MAX_TEXT_CHARS_BATCH", "500"))
MAX_REF_AUDIO_B64_BYTES = 6 * 1024 * 1024  # 6 MB Base64 string limit
MAX_BATCH_OUTPUT_B64_BYTES = 8 * 1024 * 1024  # 8 MB Base64 WAV limit
FFMPEG_TIMEOUT_SECONDS = 10.0
MAX_STREAM_BATCH_BYTES = 256 * 1024  # About 2.7s of 48 kHz PCM16 per stream message
PRODUCER_JOIN_TIMEOUT_SECONDS = 10.0

_STREAM_END = object()
_OOM_MARKERS = ("out of memory", "CUBLAS_STATUS_ALLOC_FAILED", "CUDNN_STATUS_ALLOC_FAILED")

ALLOWED_FIELDS = {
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

# Global worker state
_pending_oom_cleanup: bool = False
_needs_restart: bool = False
_ref_cache: OrderedDict[str, Path] = OrderedDict()
_cache_lock = threading.Lock()


# ==============================================================================
# Exception & Error Management
# ==============================================================================
class WorkerError(Exception):
    """Business and validation error carrying structured error_code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _is_oom_error(exc: BaseException) -> bool:
    """Recursively inspect exception cause/context to detect CUDA OOM."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, torch.cuda.OutOfMemoryError):
            return True
        if isinstance(cur, RuntimeError) and any(m in str(cur) for m in _OOM_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _schedule_worker_restart_if_unhealthy() -> None:
    """Perform a probe allocation on GPU. If unhealthy, schedule worker replacement."""
    global _needs_restart
    if not torch.cuda.is_available():
        return  # Local or CPU/MPS environment: skip CUDA probe
    try:
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except Exception:
        logger.error("GPU probe allocation failed after OOM cleanup. Scheduling worker restart.")
        _needs_restart = True


# ==============================================================================
# Audio Formatting & Helper Functions
# ==============================================================================
def to_pcm16_bytes(chunk: Any) -> bytes:
    """Normalize an audio chunk into raw PCM16 little-endian bytes.

    Handles raw bytes, PyTorch tensors (detached from GPU), and NumPy arrays.
    """
    if isinstance(chunk, (bytes, bytearray, memoryview)):
        return bytes(chunk)

    if isinstance(chunk, torch.Tensor):
        chunk = chunk.detach().float().cpu().numpy()

    arr = np.asarray(chunk).reshape(-1)
    if arr.dtype != np.int16:
        # Convert float normalized (-1.0 to 1.0) to int16 PCM
        arr = (np.clip(arr.astype(np.float32), -1.0, 1.0) * 32767).astype("<i2")

    return arr.astype("<i2", copy=False).tobytes()


def encode_pcm16(chunk: Any) -> str:
    """Encode an audio chunk into Base64 raw PCM16 little-endian bytes."""
    return base64.b64encode(to_pcm16_bytes(chunk)).decode("ascii")


def make_cache_key(ref_b64: str, prompt_text: str | None) -> str:
    """Generate deterministic 32-hex character hash from audio base64 and prompt text."""
    h = hashlib.sha256()
    h.update(ref_b64.encode("ascii"))
    h.update(b"\0")
    h.update((prompt_text or "").encode("utf-8"))
    return h.hexdigest()[:32]


def prepare_ref_audio(req: dict[str, Any], dest: Path) -> Path:
    """Decode Base64 audio, normalize via ffmpeg to mono WAV, and validate duration."""
    b64_str = req["ref_audio_base64"]
    if len(b64_str) > MAX_REF_AUDIO_B64_BYTES:
        raise WorkerError(
            "REF_AUDIO_TOO_LARGE",
            f"Reference audio Base64 size ({len(b64_str)} bytes) exceeds 6MB limit",
        )

    try:
        raw_bytes = base64.b64decode(b64_str, validate=True)
    except (binascii.Error, ValueError) as err:
        raise WorkerError(
            "REF_AUDIO_INVALID_BASE64",
            "Invalid or corrupted reference audio Base64 string",
        ) from err

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        str(get_engine().sample_rate),
        "-f",
        "wav",
        str(dest),
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=raw_bytes,
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as err:
        raise WorkerError(
            "REF_AUDIO_UNREADABLE",
            f"ffmpeg audio normalization timed out after {FFMPEG_TIMEOUT_SECONDS}s",
        ) from err
    except Exception as exc:
        raise WorkerError(
            "REF_AUDIO_UNREADABLE",
            f"Failed to execute ffmpeg for audio normalization: {exc}",
        ) from exc

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise WorkerError(
            "REF_AUDIO_UNREADABLE",
            f"ffmpeg failed to read reference audio format: {err_msg}",
        )

    try:
        info = sf.info(str(dest))
        duration = info.duration
    except Exception as exc:
        raise WorkerError(
            "REF_AUDIO_UNREADABLE",
            f"Failed to read normalized audio metadata: {exc}",
        ) from exc

    if duration < 1.0:
        with contextlib.suppress(OSError):
            dest.unlink()
        raise WorkerError(
            "REF_AUDIO_TOO_SHORT",
            f"Reference audio is too short ({duration:.2f}s < 1.0s)",
        )

    if duration > 30.0:
        with contextlib.suppress(OSError):
            dest.unlink()
        raise WorkerError(
            "REF_AUDIO_TOO_LONG",
            f"Reference audio is too long ({duration:.2f}s > 30.0s)",
        )

    return dest


def get_ref_audio(req: dict[str, Any]) -> tuple[str, Path]:
    """Retrieve normalized reference audio from LRU cache or process anew."""
    key = make_cache_key(req["ref_audio_base64"], req.get("prompt_text"))

    with _cache_lock:
        path = _ref_cache.get(key)
        if path is not None and path.exists():
            _ref_cache.move_to_end(key)
            logger.debug("Handler reference audio cache hit for key: %s", key)
            return key, path

    dest_path = Path(tempfile.gettempdir()) / f"ref_{key}.wav"
    path = prepare_ref_audio(req, dest=dest_path)

    with _cache_lock:
        _ref_cache[key] = path
        while len(_ref_cache) > REF_CACHE_MAX:
            _, old_path = _ref_cache.popitem(last=False)
            with contextlib.suppress(OSError):
                old_path.unlink()

    return key, path


# ==============================================================================
# Input Validation
# ==============================================================================
def validate_and_prepare(inp: Any) -> dict[str, Any]:
    """Strictly validate input payload and return normalized parameters."""
    if not isinstance(inp, dict):
        raise WorkerError("INVALID_PARAM", "input must be an object (dictionary)")

    # Check for forbidden or unknown fields
    for key in inp:
        if key == "action":
            raise WorkerError(
                "INVALID_PARAM",
                "Parameter 'action' is deprecated. All requests default to Voice Cloning.",
            )
        if key == "voice_description":
            raise WorkerError(
                "INVALID_PARAM",
                "Parameter 'voice_description' is not supported in Voice Cloning mode.",
            )
        if key == "ref_audio_url":
            raise WorkerError(
                "INVALID_PARAM",
                "Parameter 'ref_audio_url' is not supported. Please send audio via 'ref_audio_base64'.",
            )
        if key not in ALLOWED_FIELDS:
            raise WorkerError("INVALID_PARAM", f"Unsupported parameter: '{key}'")

    # Validate required text
    if "text" not in inp:
        raise WorkerError("INVALID_PARAM", "Missing required parameter 'text'")
    if not isinstance(inp["text"], str):
        raise WorkerError("INVALID_PARAM", "Parameter 'text' must be a string")
    text = inp["text"].strip()
    if not text:
        raise WorkerError("INVALID_PARAM", "Parameter 'text' cannot be empty")

    # Validate required ref_audio_base64
    if "ref_audio_base64" not in inp:
        raise WorkerError("INVALID_PARAM", "Missing required parameter 'ref_audio_base64'")
    if not isinstance(inp["ref_audio_base64"], str) or not inp["ref_audio_base64"].strip():
        raise WorkerError(
            "INVALID_PARAM",
            "Parameter 'ref_audio_base64' must be a valid non-empty Base64 string",
        )

    # Validate stream boolean flag
    stream_val = inp.get("stream", True)
    if not isinstance(stream_val, bool):
        raise WorkerError("INVALID_PARAM", "Parameter 'stream' must be a boolean (true/false)")

    # Validate length based on mode
    if stream_val and len(text) > MAX_TEXT_CHARS_STREAM:
        raise WorkerError(
            "TEXT_TOO_LONG",
            f"Streaming text ({len(text)} chars) exceeds limit of {MAX_TEXT_CHARS_STREAM} chars",
        )
    if not stream_val and len(text) > MAX_TEXT_CHARS_BATCH:
        raise WorkerError(
            "TEXT_TOO_LONG_FOR_BATCH",
            f"Batch text length ({len(text)} characters) exceeds limit of {MAX_TEXT_CHARS_BATCH} characters. "
            "Please use stream=true for longer texts.",
        )

    # Validate speed
    speed = float(inp.get("speed", 1.0))
    if stream_val and speed != 1.0:
        raise WorkerError("INVALID_PARAM", "Parameter 'speed' is only supported when stream=false")

    # Validate prompt_text
    prompt_text = inp.get("prompt_text")
    if prompt_text is not None and not isinstance(prompt_text, str):
        raise WorkerError("INVALID_PARAM", "Parameter 'prompt_text' must be a string")

    # Validate optional synthesis parameters
    language = str(inp.get("language", "auto")).strip().lower()
    timesteps = int(inp.get("timesteps", 10))
    cfg_value = float(inp.get("cfg_value", 2.0))
    seed = int(inp["seed"]) if inp.get("seed") is not None else None

    return {
        "text": text,
        "ref_audio_base64": inp["ref_audio_base64"].strip(),
        "prompt_text": prompt_text.strip() if prompt_text else None,
        "stream": stream_val,
        "language": language,
        "speed": speed,
        "timesteps": timesteps,
        "cfg_value": cfg_value,
        "seed": seed,
    }


# ==============================================================================
# Execution Branches: Streaming & Batch
# ==============================================================================
def _produce_pcm(chunks: Iterable[Any], pending: queue.SimpleQueue[Any]) -> None:
    """Run the engine to completion, queueing PCM bytes, then the end marker or the failure."""
    try:
        for chunk in chunks:
            pending.put(to_pcm16_bytes(chunk))
    except BaseException as exc:  # noqa: BLE001 - re-raised on the handler thread
        pending.put(exc)
    else:
        pending.put(_STREAM_END)


def _iter_pcm_batches(pending: queue.SimpleQueue[Any]) -> Iterator[bytes]:
    """Yield PCM from the producer, joining whatever piled up since the previous batch."""
    finished = False
    while not finished:
        batch = bytearray()
        item = pending.get()
        while True:
            if isinstance(item, BaseException):
                raise item
            if item is _STREAM_END:
                finished = True
                break
            batch += item
            if len(batch) >= MAX_STREAM_BATCH_BYTES:
                break
            try:
                item = pending.get_nowait()
            except queue.Empty:
                break
        if batch:
            yield bytes(batch)


def run_stream(req: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Execute streaming voice cloning yielding structured envelope chunks.

    The Runpod SDK awaits an HTTP POST for every yielded item and only then resumes this
    generator. The engine therefore runs on its own thread, so uploads never pause generation.
    """
    cancel_event = threading.Event()
    active_engine = get_engine()
    producer: threading.Thread | None = None
    try:
        cache_key, ref_path = get_ref_audio(req)
        sr = active_engine.sample_rate

        # 1. Emit metadata chunk
        yield {
            "type": "meta",
            "sample_rate": sr,
            "channels": 1,
            "format": "pcm_s16le",
        }

        # 2. Emit raw audio PCM batches while the engine generates on its own thread
        chunks = active_engine.synthesize_streaming(
            text=req["text"],
            language=req["language"],
            reference_wav=ref_path,
            prompt_text=req["prompt_text"],
            voice_id=cache_key,
            cfg_value=req["cfg_value"],
            timesteps=req["timesteps"],
            seed=req["seed"],
            cancel_event=cancel_event,
        )
        pending: queue.SimpleQueue[Any] = queue.SimpleQueue()
        producer = threading.Thread(target=_produce_pcm, args=(chunks, pending), daemon=True)
        transport = StreamStats(time.perf_counter(), sr)
        upload_seconds = 0.0
        total_chunks = 0
        producer.start()

        for pcm in _iter_pcm_batches(pending):
            upload_start = time.perf_counter()
            yield {
                "type": "audio",
                "index": total_chunks,
                "chunk": base64.b64encode(pcm).decode("ascii"),
            }
            # Resumed once the SDK has finished posting the batch to Runpod
            uploaded_at = time.perf_counter()
            upload_seconds += uploaded_at - upload_start
            transport.add_delivery(uploaded_at, len(pcm))
            total_chunks += 1

        if total_chunks == 0:
            raise WorkerError("INFERENCE_ERROR", "Engine produced no audio chunks for this request")

        # 3. Emit completion chunk
        yield {
            "type": "done",
            "total_chunks": total_chunks,
            "metrics": {
                **active_engine.last_metrics,
                "transport": {"upload_seconds": round(upload_seconds, 3), **transport.summary()},
            },
        }
    finally:
        cancel_event.set()
        if producer is not None:
            producer.join(timeout=PRODUCER_JOIN_TIMEOUT_SECONDS)


def run_batch(req: dict[str, Any]) -> dict[str, Any]:
    """Execute synchronous batch voice cloning returning full Base64 WAV."""
    active_engine = get_engine()
    cache_key, ref_path = get_ref_audio(req)
    audio = active_engine.synthesize(
        text=req["text"],
        language=req["language"],
        reference_wav=ref_path,
        prompt_text=req["prompt_text"],
        voice_id=cache_key,
        cfg_value=req["cfg_value"],
        timesteps=req["timesteps"],
        seed=req["seed"],
        speed=req["speed"],
    )

    wav_bytes = audio_to_wav_bytes(audio, sample_rate=active_engine.sample_rate)
    b64_audio = base64.b64encode(wav_bytes).decode("ascii")

    if len(b64_audio) > MAX_BATCH_OUTPUT_B64_BYTES:
        raise WorkerError(
            "TEXT_TOO_LONG_FOR_BATCH",
            f"Generated audio size ({len(b64_audio)} bytes) exceeds safe payload limit of 8MB. "
            "Please use stream=true.",
        )

    return {
        "status": "success",
        "audio_base64": b64_audio,
        "format": "wav",
        "sample_rate": active_engine.sample_rate,
        "metrics": active_engine.last_metrics,
    }


# ==============================================================================
# Runpod Serverless Entrypoint Handler
# ==============================================================================
def handler(job: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Runpod Serverless Generator handler function."""
    global _pending_oom_cleanup, _needs_restart

    # 1. Clean up VRAM from prior OOM once execution frame has released allocations
    if _pending_oom_cleanup:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _schedule_worker_restart_if_unhealthy()
        _pending_oom_cleanup = False

    # 2. Replace unhealthy worker process if hardware state corrupted
    if _needs_restart:
        logger.error("Worker failed to recover after OOM. Exiting process for Runpod replacement.")
        os._exit(1)
        return

    stream = False
    try:
        req = validate_and_prepare(job.get("input"))
        stream = req["stream"]
        if stream:
            yield from run_stream(req)
        else:
            yield run_batch(req)
    except WorkerError as err:
        if stream:
            yield {
                "type": "error",
                "error_code": err.code,
                "message": err.message,
            }
        raise
    except Exception as err:
        if _is_oom_error(err):
            _pending_oom_cleanup = True
            if stream:
                yield {
                    "type": "error",
                    "error_code": "CUDA_OOM",
                    "message": "Out of GPU memory",
                }
            raise WorkerError("CUDA_OOM", "Out of GPU memory") from None

        logger.exception("Unexpected error during audio synthesis")
        if stream:
            yield {
                "type": "error",
                "error_code": "INFERENCE_ERROR",
                "message": "Internal error during audio synthesis",
            }
        raise WorkerError("INFERENCE_ERROR", "Internal error during audio synthesis") from None


# ==============================================================================
# Engine Initialization & Worker Startup
# ==============================================================================
engine: VoiceEngine | None = None


def init_engine() -> VoiceEngine:
    """Eagerly initialize and warm up VoiceEngine singleton, failing fast on error."""
    global engine
    logger.info("Initializing VoiceEngine singleton for Runpod Serverless...")
    try:
        eng = VoiceEngine.from_config()
        eng.load_model()
        logger.info("Running engine warmup...")
        eng.warmup()
    except Exception:
        logger.exception("Engine init/warmup failed, exiting so Runpod marks worker unhealthy")
        sys.exit(1)

    logger.info("Engine ready")
    engine = eng
    return engine


def get_engine() -> VoiceEngine:
    """Retrieve or lazily initialize the singleton VoiceEngine."""
    global engine
    if engine is None:
        engine = init_engine()
    return engine


if __name__ == "__main__":
    init_engine()
    logger.info("Starting Runpod Serverless worker loop...")
    runpod.serverless.start(
        {
            "handler": handler,
            "return_aggregate_stream": True,
        }
    )
