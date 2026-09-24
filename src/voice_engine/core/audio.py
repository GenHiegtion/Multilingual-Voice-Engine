"""Audio encoding, conversion, and post-processing utilities."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np
import soundfile as sf

log = logging.getLogger("voice_engine.core.audio")

DEFAULT_SAMPLE_RATE = 48000


def audio_to_pcm_bytes(audio: np.ndarray) -> bytes:
    """Convert numpy float32 or int16 audio array to raw int16 mono PCM bytes."""
    if audio.dtype != np.int16:
        clipped = np.clip(audio, -1.0, 1.0)
        int16_audio = (clipped * 32767.0).astype(np.int16)
    else:
        int16_audio = audio
    return int16_audio.tobytes()


def audio_to_wav_bytes(audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Encode numpy audio array to in-memory WAV container bytes."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def save_audio(wav: np.ndarray, output_path: str | Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> Path:
    """Save a generated audio array as a WAV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sample_rate)
    return path


def apply_time_stretch(audio: np.ndarray, speed: float) -> np.ndarray:
    """Modify speech rate using librosa time_stretch if speed != 1.0."""
    if len(audio) == 0 or abs(speed - 1.0) <= 1e-3 or speed <= 0:
        return audio

    import warnings

    import librosa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        stretched = librosa.effects.time_stretch(audio, rate=float(speed))
        return np.ascontiguousarray(stretched, dtype=np.float32)
