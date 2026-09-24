"""Core Text-to-Speech engine wrapping VoxCPM2."""

from __future__ import annotations

import io
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf
import torch

from voice_engine.core.config import Settings, get_settings, resolve_model_path, validate_language
from voice_engine.core.device import resolve_device, resolve_optimize, safe_inference
from voice_engine.core.exceptions import AudioTooLongError

if TYPE_CHECKING:
    pass

log = logging.getLogger("voice_engine.core.engine")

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


class VoiceEngine:
    """High-level wrapper around VoxCPM2 providing TTS, Voice Design, and Voice Cloning."""

    def __init__(
        self,
        model_name: str = "models/voxcpm",
        device: str = "auto",
        optimize: bool | None = None,
        load_denoiser: bool = False,
        config: Settings | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.model_name = model_name
        self._device = resolve_device(device)
        self._optimize = resolve_optimize(self._device) if optimize is None else optimize
        self._load_denoiser = load_denoiser
        self._voxcpm: Any = None
        self._sample_rate: int = DEFAULT_SAMPLE_RATE
        self.last_metrics: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config: Settings | None = None) -> VoiceEngine:
        """Instantiate VoiceEngine from a Settings configuration instance."""
        cfg = config or get_settings()
        dev = resolve_device(cfg.device)
        opt = resolve_optimize(dev)
        return cls(
            model_name=cfg.model_name,
            device=dev,
            optimize=opt,
            load_denoiser=cfg.load_denoiser,
            config=cfg,
        )

    @property
    def device(self) -> str:
        """Resolved device string ('mps', 'cuda', 'cpu', etc.)."""
        return self._device

    @property
    def sample_rate(self) -> int:
        """Model audio sample rate in Hz (default 48000 Hz)."""
        return self._sample_rate

    def load_model(self) -> None:
        """Load VoxCPM2 checkpoint into memory, checking local models/ first."""
        if self._voxcpm is not None:
            return

        model_path = resolve_model_path(self.model_name)
        log.info(
            "Loading VoxCPM model from '%s' on device '%s' (optimize=%s, load_denoiser=%s)...",
            model_path,
            self._device,
            self._optimize,
            self._load_denoiser,
        )

        try:
            from voxcpm import VoxCPM  # type: ignore[import-untyped]
        except ImportError as err:
            raise ImportError(
                "VoxCPM is not installed. Please run 'uv sync' or 'pip install voxcpm'."
            ) from err

        self._voxcpm = VoxCPM.from_pretrained(
            hf_model_id=model_path,
            device=self._device,
            optimize=self._optimize,
            load_denoiser=self._load_denoiser,
        )
        if hasattr(self._voxcpm, "sample_rate") and isinstance(self._voxcpm.sample_rate, int):
            self._sample_rate = self._voxcpm.sample_rate

        log.info("VoxCPM model successfully loaded from %s.", model_path)

    def _ensure_loaded(self) -> None:
        if self._voxcpm is None:
            self.load_model()

    def _validate_language(self, language: str) -> str:
        """Validate and normalize language code (e.g. 'vn' -> 'vi')."""
        return validate_language(language)

    def _validate_length(self, text: str) -> None:
        """Validate input text length to prevent memory saturation."""
        estimated_seconds = len(text.strip()) / 12.0
        max_sec = self.config.max_audio_seconds
        if estimated_seconds > max_sec:
            raise AudioTooLongError(
                f"Input text length ({len(text)} chars, approx {estimated_seconds:.1f}s) "
                f"exceeds maximum allowed duration limit of {max_sec}s."
            )

    @staticmethod
    def format_text_with_description(text: str, voice_description: str | None = None) -> str:
        """Format input text with Voice Design prompt: (description)text."""
        stripped_text = text.strip()
        if not voice_description:
            return stripped_text
        desc = voice_description.strip()
        if not desc:
            return stripped_text
        if desc.startswith("(") and desc.endswith(")"):
            return f"{desc}{stripped_text}"
        return f"({desc}){stripped_text}"

    def _prepare_generation_kwargs(
        self,
        text: str,
        voice_description: str | None = None,
        reference_wav: str | Path | None = None,
        prompt_wav: str | Path | None = None,
        prompt_text: str | None = None,
        cfg_value: float = 2.0,
        timesteps: int = 10,
    ) -> dict[str, Any]:
        full_text = self.format_text_with_description(text, voice_description)
        kwargs: dict[str, Any] = {
            "text": full_text,
            "cfg_value": cfg_value,
            "inference_timesteps": timesteps,
        }

        if prompt_wav is not None and prompt_text is not None:
            kwargs["prompt_wav_path"] = str(prompt_wav)
            kwargs["prompt_text"] = prompt_text
            if reference_wav is not None:
                kwargs["reference_wav_path"] = str(reference_wav)
        elif reference_wav is not None:
            kwargs["reference_wav_path"] = str(reference_wav)
        elif prompt_wav is not None:
            kwargs["reference_wav_path"] = str(prompt_wav)

        return kwargs

    def warmup(self) -> None:
        """Pre-warm the model with a brief synthesis to compile shaders and allocate caches."""
        self._ensure_loaded()
        log.info("Warming up VoxCPM engine (compiling shaders and initializing buffers)...")
        start = time.perf_counter()
        try:
            _ = self.synthesize(
                text="Hello world.",
                language="en",
                timesteps=5,
                cfg_value=1.5,
            )
            log.info("VoxCPM engine warm-up completed in %.2fs.", time.perf_counter() - start)
        except Exception as exc:
            log.warning("VoxCPM warm-up encountered an error: %s (non-fatal, continuing)", exc)

    def synthesize(
        self,
        text: str,
        language: str = "en",
        voice_description: str | None = None,
        reference_wav: str | Path | None = None,
        prompt_wav: str | Path | None = None,
        prompt_text: str | None = None,
        cfg_value: float = 2.0,
        timesteps: int = 10,
        seed: int | None = None,
        speed: float = 1.0,
        return_metrics: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Synchronously synthesize speech from text.

        Pure synchronous call without internal thread pools or signal alarms.
        Timeout management is handled at the caller API layer.
        """
        self._ensure_loaded()
        norm_lang = self._validate_language(language)
        self._validate_length(text)

        kwargs = self._prepare_generation_kwargs(
            text=text,
            voice_description=voice_description,
            reference_wav=reference_wav,
            prompt_wav=prompt_wav,
            prompt_text=prompt_text,
            cfg_value=cfg_value,
            timesteps=timesteps,
        )

        start_time = time.perf_counter()
        first_chunk_time: float | None = None
        log.info(
            "Starting synthesis (length: %d chars, lang: %s, timesteps: %d, speed: %.2fx)",
            len(text),
            norm_lang,
            timesteps,
            speed,
        )

        def _call_generate() -> np.ndarray:
            nonlocal first_chunk_time
            if hasattr(self._voxcpm, "_generate") and callable(self._voxcpm._generate):
                chunks: list[np.ndarray] = []
                for chunk in self._voxcpm._generate(**kwargs, streaming=True):
                    if first_chunk_time is None:
                        first_chunk_time = time.perf_counter()
                    if isinstance(chunk, tuple):
                        chunk = chunk[0]
                    chunks.append(np.asarray(chunk, dtype=np.float32))
                if chunks:
                    return np.concatenate(chunks, axis=-1)

            if hasattr(self._voxcpm, "generate"):
                res = self._voxcpm.generate(**kwargs)
                if first_chunk_time is None:
                    first_chunk_time = time.perf_counter()
                return res

            res = next(self._voxcpm._generate(**kwargs, streaming=False))
            if first_chunk_time is None:
                first_chunk_time = time.perf_counter()
            return res

        try:
            audio = safe_inference(_call_generate, primary_device=self._device)
        finally:
            if self._device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            elif self._device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

        if isinstance(audio, tuple):
            audio = audio[0]

        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)

        if len(audio) > 0 and abs(speed - 1.0) > 1e-3 and speed > 0:
            import warnings

            import librosa

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=FutureWarning)
                audio = np.ascontiguousarray(
                    librosa.effects.time_stretch(audio, rate=float(speed)),
                    dtype=np.float32,
                )

        end_time = time.perf_counter()
        elapsed = end_time - start_time
        ttfc = (first_chunk_time - start_time) if first_chunk_time is not None else elapsed
        audio_duration = float(len(audio) / max(self.sample_rate, 1))
        rtf = elapsed / max(audio_duration, 0.001)

        self.last_metrics = {
            "total_time_seconds": round(elapsed, 3),
            "time_to_first_chunk_seconds": round(ttfc, 3),
            "audio_duration_seconds": round(audio_duration, 3),
            "real_time_factor": round(rtf, 2),
            "sample_rate": self.sample_rate,
            "text_length": len(text),
            "language": norm_lang,
            "speed": round(float(speed), 2),
        }

        log.info(
            "Synthesis finished in %.2fs (Time to first sound: %.2fs, audio: %.2fs, "
            "RTF: %.2fx, speed: %.2fx) | chars=%d, lang=%s",
            elapsed,
            ttfc,
            audio_duration,
            rtf,
            speed,
            len(text),
            norm_lang,
        )

        if return_metrics:
            return audio, self.last_metrics
        return audio

    def synthesize_streaming(
        self,
        text: str,
        language: str = "en",
        voice_description: str | None = None,
        reference_wav: str | Path | None = None,
        prompt_wav: str | Path | None = None,
        prompt_text: str | None = None,
        cfg_value: float = 2.0,
        timesteps: int = 10,
        seed: int | None = None,
        chunk_size: int = 4800,
    ) -> Iterator[bytes]:
        """Yield raw PCM audio bytes (int16, 48kHz, mono)."""
        self._ensure_loaded()
        norm_lang = self._validate_language(language)
        self._validate_length(text)

        kwargs = self._prepare_generation_kwargs(
            text=text,
            voice_description=voice_description,
            reference_wav=reference_wav,
            prompt_wav=prompt_wav,
            prompt_text=prompt_text,
            cfg_value=cfg_value,
            timesteps=timesteps,
        )

        start_time = time.perf_counter()
        first_chunk_time: float | None = None
        log.info(
            "Starting streaming synthesis (length: %d chars, lang: %s, timesteps: %d)",
            len(text),
            norm_lang,
            timesteps,
        )

        if hasattr(self._voxcpm, "_generate") and callable(self._voxcpm._generate):

            def _stream_gen() -> Iterator[bytes]:
                nonlocal first_chunk_time
                chunk_count = 0
                for chunk in self._voxcpm._generate(**kwargs, streaming=True):
                    if first_chunk_time is None:
                        first_chunk_time = time.perf_counter()
                        ttfc = first_chunk_time - start_time
                        log.info("First streaming audio chunk generated in %.2fs", ttfc)
                    chunk_count += 1
                    if isinstance(chunk, tuple):
                        chunk = chunk[0]
                    chunk_arr = np.asarray(chunk, dtype=np.float32)
                    yield audio_to_pcm_bytes(chunk_arr)
                total_elapsed = time.perf_counter() - start_time
                log.info(
                    "Streaming synthesis finished in %.2fs (%d chunks yielded)",
                    total_elapsed,
                    chunk_count,
                )

            yield from _stream_gen()
            return

        full_audio = self.synthesize(
            text=text,
            language=norm_lang,
            voice_description=voice_description,
            reference_wav=reference_wav,
            prompt_wav=prompt_wav,
            prompt_text=prompt_text,
            cfg_value=cfg_value,
            timesteps=timesteps,
            seed=seed,
        )

        total_samples = len(full_audio)
        for i in range(0, total_samples, chunk_size):
            chunk = full_audio[i : i + chunk_size]
            yield audio_to_pcm_bytes(chunk)

    def save_audio(self, wav: np.ndarray, output_path: str | Path) -> Path:
        """Save a generated audio array as a WAV file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), wav, self.sample_rate)
        return path
