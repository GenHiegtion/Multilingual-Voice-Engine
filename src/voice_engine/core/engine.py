"""Core Text-to-Speech engine wrapping VoxCPM2."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from voice_engine.core.audio import (
    DEFAULT_SAMPLE_RATE,
    apply_time_stretch,
    audio_to_pcm_bytes,
    audio_to_wav_bytes,
)
from voice_engine.core.audio import (
    save_audio as save_audio_file,
)
from voice_engine.core.config import Settings, get_settings, resolve_model_path, validate_language
from voice_engine.core.device import resolve_device, resolve_optimize, safe_inference
from voice_engine.core.exceptions import AudioTooLongError

if TYPE_CHECKING:
    pass

log = logging.getLogger("voice_engine.core.engine")

__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "VoiceEngine",
    "audio_to_pcm_bytes",
    "audio_to_wav_bytes",
]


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
        target_path = Path(model_path)
        is_local_ready = target_path.exists() and (target_path / "model.safetensors").exists()
        if not is_local_ready and getattr(self.config, "auto_download", True):
            dest_dir = target_path if str(target_path).startswith("models") else Path("models/voxcpm")
            if not (dest_dir / "model.safetensors").exists():
                repo_id = (
                    self.model_name
                    if "/" in self.model_name and not str(self.model_name).startswith("models")
                    else "openbmb/VoxCPM2"
                )
                log.info(
                    "Local checkpoint not found at '%s'. Automatically downloading '%s' into '%s'...",
                    dest_dir,
                    repo_id,
                    dest_dir,
                )
                from huggingface_hub import snapshot_download

                dest_dir.mkdir(parents=True, exist_ok=True)
                snapshot_download(
                    repo_id=repo_id,
                    local_dir=str(dest_dir),
                    local_dir_use_symlinks=False,
                )
                model_path = str(dest_dir)
                log.info("VoxCPM model successfully downloaded to %s.", dest_dir)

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
        """Validate and normalize language code (e.g. ISO 639-1 'vi')."""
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
        language: str = "auto",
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
        chunk_intervals: list[float] = []
        last_chunk_time: float = start_time
        chunk_count = 0
        chunk_duration = 0.0

        log.info(
            "Starting synthesis (length: %d chars, lang: %s, timesteps: %d, speed: %.2fx)",
            len(text),
            norm_lang,
            timesteps,
            speed,
        )

        def _call_generate() -> np.ndarray:
            nonlocal first_chunk_time, last_chunk_time, chunk_count, chunk_duration
            if hasattr(self._voxcpm, "_generate") and callable(self._voxcpm._generate):
                chunks: list[np.ndarray] = []
                for chunk in self._voxcpm._generate(**kwargs, streaming=True):
                    now = time.perf_counter()
                    chunk_count += 1
                    if first_chunk_time is None:
                        first_chunk_time = now
                    else:
                        chunk_intervals.append(now - last_chunk_time)
                    last_chunk_time = now

                    if isinstance(chunk, tuple):
                        chunk = chunk[0]
                    arr = np.asarray(chunk, dtype=np.float32)
                    if chunk_duration == 0.0 and len(arr) > 0:
                        chunk_duration = len(arr) / max(self.sample_rate, 1)
                    chunks.append(arr)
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

        audio = apply_time_stretch(audio, speed=speed)

        end_time = time.perf_counter()
        elapsed = end_time - start_time
        ttfc = (first_chunk_time - start_time) if first_chunk_time is not None else elapsed
        avg_chunk_interval = sum(chunk_intervals) / len(chunk_intervals) if chunk_intervals else 0.0
        audio_duration = float(len(audio) / max(self.sample_rate, 1))
        rtf = elapsed / max(audio_duration, 0.001)

        self.last_metrics = {
            "total_time_seconds": round(elapsed, 3),
            "time_to_first_chunk_seconds": round(ttfc, 3),
            "avg_chunk_interval_seconds": round(avg_chunk_interval, 3),
            "chunk_duration_seconds": round(chunk_duration, 3),
            "chunk_count": chunk_count,
            "audio_duration_seconds": round(audio_duration, 3),
            "real_time_factor": round(rtf, 2),
            "sample_rate": self.sample_rate,
            "text_length": len(text),
            "language": norm_lang,
            "speed": round(float(speed), 2),
        }

        interval_msg = f", inter-chunk: avg {avg_chunk_interval:.3f}s" if chunk_count > 1 else ""
        chunk_dur_msg = f" [chunk audio: {chunk_duration:.2f}s]" if chunk_duration > 0 else ""
        log.info(
            "Synthesis finished in %.2fs (Time to first sound: %.2fs%s%s, audio: %.2fs, "
            "RTF: %.2fx, speed: %.2fx) | chars=%d, lang=%s",
            elapsed,
            ttfc,
            interval_msg,
            chunk_dur_msg,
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
        language: str = "auto",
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
                last_time = start_time
                intervals: list[float] = []
                for chunk in self._voxcpm._generate(**kwargs, streaming=True):
                    now = time.perf_counter()
                    chunk_count += 1
                    if first_chunk_time is None:
                        first_chunk_time = now
                        ttfc = first_chunk_time - start_time
                        log.info("First streaming audio chunk generated in %.2fs (Time to first sound)", ttfc)
                    else:
                        interval = now - last_time
                        intervals.append(interval)
                        log.debug(
                            "Streaming chunk %d yielded (interval: %.3fs)",
                            chunk_count,
                            interval,
                        )
                    last_time = now
                    if isinstance(chunk, tuple):
                        chunk = chunk[0]
                    chunk_arr = np.asarray(chunk, dtype=np.float32)
                    yield audio_to_pcm_bytes(chunk_arr)
                total_elapsed = time.perf_counter() - start_time
                avg_interval = sum(intervals) / len(intervals) if intervals else 0.0
                log.info(
                    "Streaming synthesis finished in %.2fs (%d chunks yielded, avg chunk interval: %.3fs)",
                    total_elapsed,
                    chunk_count,
                    avg_interval,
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
        return save_audio_file(wav, output_path, self.sample_rate)
