"""Tests for reference clip normalization and its LRU cache (uses the ffmpeg binary)."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
import soundfile as sf

from tests.serving.helpers import make_wav_base64, requires_ffmpeg
from voice_engine.serving.errors import ServingError
from voice_engine.serving.ref_audio import (
    CACHE_KEY_HEX_CHARS,
    RefAudioCache,
    make_cache_key,
    normalize_ref_audio,
)


def test_make_cache_key_same_input_is_stable_and_prompt_text_changes_it(wav_b64: str) -> None:
    k1 = make_cache_key(wav_b64, "Text A")
    assert k1 == make_cache_key(wav_b64, "Text A")
    assert k1 != make_cache_key(wav_b64, "Text B")
    assert make_cache_key(wav_b64, None) == make_cache_key(wav_b64, "")
    assert len(k1) == CACHE_KEY_HEX_CHARS


@requires_ffmpeg
def test_normalize_ref_audio_other_rate_becomes_mono_at_target_rate(tmp_path: Path) -> None:
    dest = normalize_ref_audio(make_wav_base64(sr=16000), tmp_path / "ref.wav", sample_rate=48000)
    info = sf.info(str(dest))
    assert (info.samplerate, info.channels) == (48000, 1)
    assert info.duration == pytest.approx(2.0, abs=0.05)


@requires_ffmpeg
@pytest.mark.parametrize(
    "ref,code",
    [
        ("not base64!", "REF_AUDIO_INVALID_BASE64"),
        (base64.b64encode(b"definitely not audio").decode(), "REF_AUDIO_UNREADABLE"),
        (make_wav_base64(duration_sec=0.5), "REF_AUDIO_TOO_SHORT"),
        (make_wav_base64(duration_sec=31.0, sr=8000), "REF_AUDIO_TOO_LONG"),
        ("A" * (6 * 1024 * 1024 + 4), "REF_AUDIO_TOO_LARGE"),
    ],
    # Explicit ids: otherwise pytest -v prints the raw base64 payloads (MBs of text).
    ids=["invalid_base64", "unreadable", "too_short", "too_long", "too_large"],
)
def test_normalize_ref_audio_bad_clip_raises_code_and_leaves_no_file(
    tmp_path: Path, ref: str, code: str
) -> None:
    dest = tmp_path / "ref.wav"
    with pytest.raises(ServingError) as exc_info:
        normalize_ref_audio(ref, dest, sample_rate=48000)
    assert exc_info.value.code == code
    assert not dest.exists()


@requires_ffmpeg
def test_ref_audio_cache_repeated_clip_reuses_normalized_file(tmp_path: Path, wav_b64: str) -> None:
    cache = RefAudioCache(sample_rate=48000, cache_dir=tmp_path)
    key, path = cache.get(wav_b64, None)
    mtime = path.stat().st_mtime_ns

    assert cache.get(wav_b64, None) == (key, path)
    assert path.stat().st_mtime_ns == mtime
    assert len(cache) == 1


@requires_ffmpeg
def test_ref_audio_cache_over_capacity_evicts_least_recently_used(tmp_path: Path, wav_b64: str) -> None:
    cache = RefAudioCache(sample_rate=48000, max_entries=2, cache_dir=tmp_path)
    _, first = cache.get(wav_b64, "a")
    _, second = cache.get(wav_b64, "b")
    cache.get(wav_b64, "a")  # "b" is now the least recently used
    _, third = cache.get(wav_b64, "c")

    assert len(cache) == 2
    assert first.exists() and third.exists()
    assert not second.exists()
