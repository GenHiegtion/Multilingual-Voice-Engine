"""Reference clip decoding, ffmpeg normalization and an on-disk LRU cache keyed by content."""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import logging
import subprocess
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import soundfile as sf

from voice_engine.serving.errors import ServingError

log = logging.getLogger(__name__)

MAX_REF_AUDIO_B64_BYTES = 6 * 1024 * 1024
MIN_REF_SECONDS = 1.0
MAX_REF_SECONDS = 30.0
FFMPEG_TIMEOUT_SECONDS = 10.0
DEFAULT_CACHE_SIZE = 32
CACHE_KEY_HEX_CHARS = 32


def make_cache_key(ref_audio_base64: str, prompt_text: str | None) -> str:
    """Return a stable hex key for a reference clip and its transcript."""
    h = hashlib.sha256()
    h.update(ref_audio_base64.encode("ascii"))
    h.update(b"\0")
    h.update((prompt_text or "").encode("utf-8"))
    return h.hexdigest()[:CACHE_KEY_HEX_CHARS]


def _decode_base64(ref_audio_base64: str) -> bytes:
    if len(ref_audio_base64) > MAX_REF_AUDIO_B64_BYTES:
        raise ServingError(
            "REF_AUDIO_TOO_LARGE",
            f"Reference audio Base64 size ({len(ref_audio_base64)} bytes) exceeds 6MB limit",
        )
    try:
        return base64.b64decode(ref_audio_base64, validate=True)
    except (binascii.Error, ValueError) as err:
        raise ServingError(
            "REF_AUDIO_INVALID_BASE64",
            "Invalid or corrupted reference audio Base64 string",
        ) from err


def _run_ffmpeg(raw_bytes: bytes, dest: Path, sample_rate: int) -> None:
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
        str(sample_rate),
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
        raise ServingError(
            "REF_AUDIO_UNREADABLE",
            f"ffmpeg audio normalization timed out after {FFMPEG_TIMEOUT_SECONDS}s",
        ) from err
    except OSError as err:
        raise ServingError(
            "REF_AUDIO_UNREADABLE",
            f"Failed to execute ffmpeg for audio normalization: {err}",
        ) from err

    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise ServingError("REF_AUDIO_UNREADABLE", f"ffmpeg failed to read reference audio format: {err_msg}")


def _check_duration(dest: Path) -> None:
    try:
        duration = sf.info(str(dest)).duration
    except (RuntimeError, OSError) as err:  # soundfile raises RuntimeError subclasses
        raise ServingError(
            "REF_AUDIO_UNREADABLE", f"Failed to read normalized audio metadata: {err}"
        ) from err

    if duration < MIN_REF_SECONDS:
        raise ServingError(
            "REF_AUDIO_TOO_SHORT",
            f"Reference audio is too short ({duration:.2f}s < {MIN_REF_SECONDS}s)",
        )
    if duration > MAX_REF_SECONDS:
        raise ServingError(
            "REF_AUDIO_TOO_LONG",
            f"Reference audio is too long ({duration:.2f}s > {MAX_REF_SECONDS}s)",
        )


def normalize_ref_audio(ref_audio_base64: str, dest: Path, sample_rate: int) -> Path:
    """Decode a Base64 clip, convert it to a mono WAV at ``sample_rate`` and check its length."""
    raw_bytes = _decode_base64(ref_audio_base64)
    _run_ffmpeg(raw_bytes, dest, sample_rate)
    try:
        _check_duration(dest)
    except ServingError:
        with contextlib.suppress(OSError):
            dest.unlink()
        raise
    return dest


class RefAudioCache:
    """Normalized reference clips on disk, least recently used removed beyond ``max_entries``."""

    def __init__(
        self,
        sample_rate: int,
        max_entries: int = DEFAULT_CACHE_SIZE,
        cache_dir: Path | None = None,
    ) -> None:
        self._sample_rate = sample_rate
        self._max_entries = max(max_entries, 1)
        self._dir = cache_dir or Path(tempfile.gettempdir())
        self._entries: OrderedDict[str, Path] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, ref_audio_base64: str, prompt_text: str | None) -> tuple[str, Path]:
        """Return ``(cache key, normalized WAV path)``, normalizing the clip on a miss."""
        key = make_cache_key(ref_audio_base64, prompt_text)
        with self._lock:
            path = self._entries.get(key)
            if path is not None and path.exists():
                self._entries.move_to_end(key)
                log.debug("Reference audio cache hit for key %s", key)
                return key, path

        path = normalize_ref_audio(ref_audio_base64, self._dir / f"ref_{key}.wav", self._sample_rate)

        with self._lock:
            self._entries[key] = path
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                old_key, old_path = self._entries.popitem(last=False)
                log.debug("Evicting reference audio %s", old_key)
                with contextlib.suppress(OSError):
                    old_path.unlink()
        return key, path
