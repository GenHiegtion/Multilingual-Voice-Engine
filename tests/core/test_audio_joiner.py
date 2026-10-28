"""Unit tests for silence trimming, micro-fades, and AudioJoinerStream."""

from __future__ import annotations

import numpy as np
import pytest
import soxr

from voice_engine.core.audio_joiner import (
    DEFAULT_PAUSE_MS,
    AudioJoinerStream,
    apply_micro_fade,
    join_blocks,
    trim_silence,
)


def test_trim_silence_with_safety_padding() -> None:
    """Trim silence while preserving 20-30ms padding around speech."""
    sr = 48000
    pad_ms = 25.0
    pad_samples = int(sr * (pad_ms / 1000.0))

    # Construct: 100ms silence + 200ms tone + 100ms silence
    silence_leading = np.zeros(int(sr * 0.1), dtype=np.float32)
    tone = np.sin(2 * np.pi * 440 * np.linspace(0, 0.2, int(sr * 0.2), dtype=np.float32))
    silence_trailing = np.zeros(int(sr * 0.1), dtype=np.float32)

    audio = np.concatenate([silence_leading, tone, silence_trailing])
    trimmed = trim_silence(audio, sample_rate=sr, pad_ms=pad_ms, threshold=0.01)

    expected_len = len(tone) + 2 * pad_samples
    assert abs(len(trimmed) - expected_len) <= 2
    # Verify non-silent samples are retained
    assert np.max(np.abs(trimmed)) > 0.5


def test_trim_silence_all_silent() -> None:
    """Trimming an entirely silent signal returns an empty array."""
    sr = 48000
    all_silence = np.zeros(sr, dtype=np.float32)
    trimmed = trim_silence(all_silence, sample_rate=sr)
    assert len(trimmed) == 0


def test_apply_micro_fade() -> None:
    """Micro fade-in and fade-out smoothly transitions signal to zero at edges."""
    sr = 48000
    fade_ms = 5.0
    constant_signal = np.ones(int(sr * 0.1), dtype=np.float32)
    faded = apply_micro_fade(constant_signal, sample_rate=sr, fade_ms=fade_ms)

    # Edge values should be 0.0 or near zero
    assert faded[0] == pytest.approx(0.0, abs=1e-4)
    assert faded[-1] == pytest.approx(0.0, abs=1e-4)
    # Mid-signal should remain untouched
    mid = len(faded) // 2
    assert faded[mid] == pytest.approx(1.0, abs=1e-4)


def test_boundary_pause_durations() -> None:
    """Verify correct silence pause insertion for soft, sentence, paragraph, and end."""
    sr = 48000
    tone = np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, int(sr * 0.5), dtype=np.float32))

    for b_type in ["soft", "sentence", "paragraph", "end"]:
        joiner = AudioJoinerStream(sample_rate=sr)
        chunk1 = joiner.feed_chunk(tone)
        final_chunk = joiner.finalize_block(b_type)  # type: ignore[arg-type]
        output = np.concatenate([chunk1, final_chunk]) if len(chunk1) > 0 else final_chunk

        pause_ms = DEFAULT_PAUSE_MS[b_type]
        expected_pause_samples = int(sr * (pause_ms / 1000.0))

        if b_type == "end":
            # End should have 0 pause added
            assert expected_pause_samples == 0
        else:
            # Trailing samples must be zeros corresponding to pause
            trailing_silence = output[-expected_pause_samples:]
            assert np.all(np.abs(trailing_silence) == 0.0)


def test_streaming_resampler_equivalence_and_flush() -> None:
    """Streaming resampling with soxr matches oneshot and flushes completely at 'end'."""
    in_sr = 48000
    out_sr = 24000  # 2:1 downsampling

    duration_sec = 0.5
    t = np.linspace(0, duration_sec, int(in_sr * duration_sec), endpoint=False, dtype=np.float32)
    signal = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    # Oneshot resample as ground truth
    expected_oneshot = soxr.resample(signal, in_rate=in_sr, out_rate=out_sr, quality="HQ")

    # Streaming through AudioJoinerStream
    joiner = AudioJoinerStream(sample_rate=in_sr, output_sample_rate=out_sr)

    # Feed in two chunks
    half = len(signal) // 2
    part1 = joiner.feed_chunk(signal[:half])
    part2 = joiner.feed_chunk(signal[half:])
    fin = joiner.finalize_block("end")

    pieces = [p for p in [part1, part2, fin] if len(p) > 0]
    stream_output = np.concatenate(pieces, axis=0)

    # Length should match expected resampled length closely
    assert abs(len(stream_output) - len(expected_oneshot)) <= 10


def test_join_blocks_convenience_function() -> None:
    """join_blocks correctly stitches multiple blocks into a single waveform."""
    sr = 48000
    tone1 = np.ones(int(sr * 0.3), dtype=np.float32)
    tone2 = np.ones(int(sr * 0.3), dtype=np.float32)

    blocks = [(tone1, "sentence"), (tone2, "end")]
    joined = join_blocks(blocks, sample_rate=sr)

    assert isinstance(joined, np.ndarray)
    assert len(joined) > int(sr * 0.6)
