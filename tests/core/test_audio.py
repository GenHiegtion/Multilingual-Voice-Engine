"""Unit tests for audio conversion, WAV packaging, and time stretching utilities."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_engine.core.audio import (
    DEFAULT_SAMPLE_RATE,
    apply_time_stretch,
    audio_to_pcm_bytes,
    audio_to_wav_bytes,
    save_audio,
)


def test_audio_to_pcm_bytes_int16():
    """Verify audio_to_pcm_bytes passes int16 arrays without alteration."""
    raw = np.array([0, 1000, -1000], dtype=np.int16)
    pcm = audio_to_pcm_bytes(raw)
    assert isinstance(pcm, bytes)
    assert len(pcm) == 6  # 3 samples * 2 bytes each


def test_audio_to_pcm_bytes_float32():
    """Verify audio_to_pcm_bytes clips and scales float32 values to int16 range."""
    raw = np.array([-1.5, 0.0, 1.5], dtype=np.float32)
    pcm = audio_to_pcm_bytes(raw)
    unpacked = np.frombuffer(pcm, dtype=np.int16)
    assert unpacked[0] == -32767
    assert unpacked[1] == 0
    assert unpacked[2] == 32767


def test_audio_to_wav_bytes():
    """Verify audio_to_wav_bytes creates valid RIFF WAV container bytes."""
    raw = np.zeros(4800, dtype=np.float32)
    wav_bytes = audio_to_wav_bytes(raw, sample_rate=DEFAULT_SAMPLE_RATE)
    assert isinstance(wav_bytes, bytes)
    assert wav_bytes.startswith(b"RIFF")

    # Read back with soundfile
    data, sr = sf.read(io.BytesIO(wav_bytes))
    assert sr == DEFAULT_SAMPLE_RATE
    assert len(data) == 4800


def test_save_audio(tmp_path: Path):
    """Verify save_audio persists wav file to target path."""
    out_file = tmp_path / "subdir" / "test_output.wav"
    raw = np.zeros(2400, dtype=np.float32)
    saved = save_audio(raw, out_file, sample_rate=24000)
    assert saved.exists()
    assert saved.is_file()

    data, sr = sf.read(str(saved))
    assert sr == 24000
    assert len(data) == 2400


def test_apply_time_stretch_noop():
    """Verify speed=1.0 returns unchanged audio array."""
    raw = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    stretched = apply_time_stretch(raw, speed=1.0)
    assert np.array_equal(stretched, raw)


def test_apply_time_stretch_active():
    """Verify speed != 1.0 modifies array length."""
    # 0.5s of 440Hz sine wave
    t = np.linspace(0, 0.5, 24000, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2 * np.pi * 440 * t)
    stretched = apply_time_stretch(sine, speed=1.5)
    # 1.5x speed means shorter audio duration
    assert len(stretched) < len(sine)
