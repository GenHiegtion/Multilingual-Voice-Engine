"""Synthetic audio and tool checks shared by the Voice Cloning service tests."""

from __future__ import annotations

import base64
import io
import shutil

import numpy as np
import pytest
import soundfile as sf

requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def make_wav_base64(duration_sec: float = 2.0, sr: int = 48000) -> str:
    """Return a synthetic sine-wave WAV of ``duration_sec`` seconds encoded as Base64."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, 0.5 * np.sin(2 * np.pi * 440.0 * t), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")
