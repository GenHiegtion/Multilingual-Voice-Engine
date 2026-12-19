"""Core Text-to-Speech engine wrapping VoxCPM2 with streaming chunking and prompt caching."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from voice_engine.core.audio import (
    DEFAULT_SAMPLE_RATE,
    apply_time_stretch,
    audio_to_pcm_bytes,
    audio_to_wav_bytes,
)
from voice_engine.core.audio import (
    save_audio as save_audio_file,
)
from voice_engine.core.audio_joiner import AudioJoinerStream, join_blocks
from voice_engine.core.audiocpp_adapter import MAX_PROMPT_SECONDS, AudioCppAdapter, load_native_model
from voice_engine.core.config import Settings, get_settings, resolve_model_path, validate_language
from voice_engine.core.device import resolve_device, resolve_optimize, safe_inference
from voice_engine.core.exceptions import AudioTooLongError, ModelNotFoundError, WarmupError
from voice_engine.core.stream_stats import StreamStats
from voice_engine.core.text import Chunk, estimate_sec, is_cjk, split_text
from voice_engine.core.voxcpm_adapter import VoxCPMAdapter

if TYPE_CHECKING:
    pass

log = logging.getLogger("voice_engine.core.engine")

# Chain modes for Voice Cloning context between blocks:
#   "anchor"   - every block continues from one fixed, healthy block of the same style. Context
#                never changes, so the voice cannot drift block after block.
#   "previous" - every block continues from the block right before it (older behaviour; small
#                deviations accumulate, louder and brighter towards the end of long texts).
ChainMode = Literal["anchor", "previous"]
CHAIN_MODES: tuple[str, ...] = ("anchor", "previous")
# Minimum duration of a block used as context: the anchor needs enough audio to carry the voice.
ANCHOR_MIN_SECONDS = 2.5
CHAIN_MIN_SECONDS = 1.0  # "previous" mode
# A block longer than this multiple of its estimated duration is treated as a runaway
# generation (repetition loop, garbage) and is never used as context.
CHAIN_MAX_DURATION_RATIO = 1.5
# Hard cap on generated length per block: a multiple of the text estimate, with a floor so short
# texts and tags still have room. Normal speech uses well under 1.2x the estimate; runaway blocks
# measured 2.5x to 6x. The model's own cap is far looser (about 6 patches per text token).
RUNAWAY_DURATION_RATIO = 2.0
RUNAWAY_MIN_SECONDS = 3.0
PATCH_SECONDS = 0.16  # one VoxCPM2 latent patch
# Amplitude above which generated audio counts as speech when measuring leading silence.
SPEECH_AMPLITUDE = 0.005

# Short, cheap synthesis that compiles kernels and allocates buffers before the first request
WARMUP_TEXT = "Hello world."
WARMUP_TIMESTEPS = 5
WARMUP_CFG_VALUE = 1.5

# audio.cpp runtime: VoxCPM2 converted to GGUF with its original dtypes (not quantized), pinned
AUDIOCPP_GGUF_REPO = "audio-cpp/audio.cpp-gguf"
AUDIOCPP_GGUF_FILE = "VoxCPM2-GGUF/voxcpm2-orig.gguf"
AUDIOCPP_GGUF_REVISION = "6cfb9fb92f11caa4c99665eff95f9ed44daad818"
# Engine device names mapped to audio.cpp backends; "auto" lets audio.cpp pick the best one
AUDIOCPP_DEVICES = {"auto": "auto", "cuda": "cuda", "mps": "metal", "cpu": "cpu"}


@dataclass
class _BlockTrace:
    """Record of a finished block used as continuation context for the next one."""

    text: str
    style: str | None
    expected_sec: float
    feats: list[Any] = field(default_factory=list)
    samples: int = 0
    chained: bool = False
    capped: bool = False
    first_piece_sec: float | None = None
    lead_samples: int | None = None

    def max_patches(self) -> int:
        """Generation cap for this block, in latent patches."""
        return math.ceil(max(self.expected_sec * RUNAWAY_DURATION_RATIO, RUNAWAY_MIN_SECONDS) / PATCH_SECONDS)

    def healthy(self, sample_rate: int, min_seconds: float) -> bool:
        """Long enough to carry the voice, not a runaway, and not cut off by the cap."""
        sec = self.samples / max(sample_rate, 1)
        return not self.capped and min_seconds <= sec <= CHAIN_MAX_DURATION_RATIO * self.expected_sec


class _ChainState:
    """Chooses the continuation context of each block within one synthesis request."""

    def __init__(self, mode: str, sample_rate: int) -> None:
        if mode not in CHAIN_MODES:
            raise ValueError(f"Unknown chain mode '{mode}'. Expected one of {CHAIN_MODES}")
        self.mode = mode
        self.sample_rate = sample_rate
        self.prev: _BlockTrace | None = None
        self.anchors: dict[str | None, _BlockTrace] = {}

    def context_for(self, style: str | None) -> _BlockTrace | None:
        """Finished block to continue from, or None to start from the reference alone."""
        if self.mode == "previous":
            prev = self.prev
            if prev is not None and prev.style == style and prev.healthy(self.sample_rate, CHAIN_MIN_SECONDS):
                return prev
            return None
        return self.anchors.get(style)

    def record(self, trace: _BlockTrace) -> None:
        """Register a finished block; the first healthy unchained block of a style is its anchor."""
        self.prev = trace
        if (
            self.mode == "anchor"
            and trace.style not in self.anchors
            and not trace.chained
            and trace.healthy(self.sample_rate, ANCHOR_MIN_SECONDS)
        ):
            self.anchors[trace.style] = trace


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
        self._backend = self.config.engine_backend
        if self._backend == "audiocpp":
            # audio.cpp picks its own device; resolving it here would import torch
            self._device = device.split(":")[0]
            self._optimize = False
        else:
            self._device = resolve_device(device)
            self._optimize = resolve_optimize(self._device) if optimize is None else optimize
        self._load_denoiser = load_denoiser
        self._voxcpm: Any = None
        self._adapter: VoxCPMAdapter | AudioCppAdapter | None = None
        self._sample_rate: int = DEFAULT_SAMPLE_RATE
        self.last_metrics: dict[str, Any] = {}
        # Hardware, versions and compile state, filled in by load_model()
        self.runtime_info: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config: Settings | None = None) -> VoiceEngine:
        """Instantiate VoiceEngine from a Settings configuration instance."""
        cfg = config or get_settings()
        if cfg.engine_backend == "audiocpp":
            return cls(model_name=cfg.audiocpp_model_path, device=cfg.device, config=cfg)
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

    @property
    def backend(self) -> str:
        """Model runtime: 'pytorch' (VoxCPM) or 'audiocpp' (audio.cpp)."""
        return self._backend

    @property
    def adapter(self) -> VoxCPMAdapter | AudioCppAdapter:
        """Underlying thread-safe model adapter."""
        self._ensure_loaded()
        if self._adapter is None:
            self._adapter = VoxCPMAdapter(self._voxcpm, cache_capacity=16)
        return self._adapter

    def load_model(self) -> None:
        """Load VoxCPM2 checkpoint into memory, checking local models/ first."""
        if self._voxcpm is not None:
            return
        if self._backend == "audiocpp":
            self._load_audiocpp()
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

        self._adapter = VoxCPMAdapter(self._voxcpm, cache_capacity=16)
        log.info("VoxCPM model successfully loaded from %s.", model_path)
        self._record_runtime_info()

    def _audiocpp_model_path(self) -> Path:
        """Local GGUF checkpoint, downloaded from the pinned repository when missing and allowed."""
        path = Path(self.model_name)
        if path.is_file():
            return path
        if not self.config.auto_download:
            raise ModelNotFoundError(f"GGUF checkpoint not found at '{path}' and AUTO_DOWNLOAD is off")
        from huggingface_hub import hf_hub_download

        log.info("GGUF checkpoint not found at '%s'; downloading %s", path, AUDIOCPP_GGUF_FILE)
        downloaded = hf_hub_download(
            AUDIOCPP_GGUF_REPO,
            AUDIOCPP_GGUF_FILE,
            revision=AUDIOCPP_GGUF_REVISION,
            local_dir=str(Path("models") / "voxcpm2-gguf"),
        )
        return Path(downloaded)

    def _load_audiocpp(self) -> None:
        model_path = self._audiocpp_model_path()
        backend = AUDIOCPP_DEVICES.get(self._device)
        if backend is None:
            raise ValueError(f"Device '{self._device}' is not supported by the audio.cpp runtime")
        log.info("Loading VoxCPM2 GGUF '%s' with audio.cpp (backend=%s)...", model_path, backend)
        start = time.perf_counter()
        model = load_native_model(
            str(model_path),
            backend,
            threads=self.config.audiocpp_threads,
            max_prompt_seconds=MAX_PROMPT_SECONDS,
        )
        self._voxcpm = model
        self._sample_rate = model.sample_rate
        self._adapter = AudioCppAdapter(model, cache_capacity=16)
        self.runtime_info = {
            "engine": "audio.cpp",
            "model_load_seconds": round(time.perf_counter() - start, 2),
            "weights": model_path.name,
            **model.info,
        }
        log.info("Runtime: %s", self.runtime_info)

    def _record_runtime_info(self) -> None:
        from voice_engine.core.runtime_info import collect_runtime_info

        tts_model = getattr(self._voxcpm, "tts_model", None)
        self.runtime_info = collect_runtime_info(self._device, self._optimize, tts_model)
        log.info("Runtime: %s", self.runtime_info)
        if self._optimize and self.runtime_info["compile_active"] is False:
            log.warning("torch.compile was requested but is not active; the model runs uncompiled")

    def _ensure_loaded(self) -> None:
        if self._voxcpm is None:
            self.load_model()
        elif self._adapter is None:
            self._adapter = VoxCPMAdapter(self._voxcpm, cache_capacity=16)

    def _validate_language(self, language: str) -> str:
        """Validate and normalize language code (e.g. ISO 639-1 'vi')."""
        return validate_language(language)

    def _validate_length(self, text: str) -> None:
        """Validate input text length using estimate_sec to prevent memory saturation."""
        estimated_seconds = estimate_sec(text)
        max_sec = float(self.config.max_audio_seconds)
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

    def warmup(self) -> None:
        """Pre-warm the model with a brief synthesis to compile shaders and allocate caches.

        Raises:
            WarmupError: If the synthesis fails or yields no audio. The caller decides whether
                that is fatal (a deployment worker should exit) or not (a local server).
        """
        self._ensure_loaded()
        log.info("Warming up VoxCPM engine (compiling shaders and initializing buffers)...")
        start = time.perf_counter()
        try:
            audio = self.synthesize(
                text=WARMUP_TEXT,
                language="en",
                timesteps=WARMUP_TIMESTEPS,
                cfg_value=WARMUP_CFG_VALUE,
            )
        except Exception as exc:
            raise WarmupError(f"Warm-up synthesis failed on device '{self._device}': {exc}") from exc
        if len(audio) == 0:
            raise WarmupError(f"Warm-up synthesis on device '{self._device}' produced no audio")
        log.info("VoxCPM engine warm-up completed in %.2fs.", time.perf_counter() - start)

    def _apply_seed(self, seed: int | None) -> None:
        """Make the next block start from the RNG state of ``seed``, for reproducible synthesis."""
        self.adapter.apply_seed(seed)

    @staticmethod
    def _styled_text(chunk: Chunk, clone_mode: str) -> str:
        """Block text with its ``(style)`` instruction prefix, as the model reads it."""
        if clone_mode == "controllable" and chunk.style:
            return f"({chunk.style}){chunk.text}"
        return chunk.text

    def _resolve_chain(self, chain_context: bool | None, chain_mode: str | None) -> tuple[bool, str]:
        enabled = self.config.clone_chain_context if chain_context is None else chain_context
        return enabled, chain_mode or self.config.clone_chain_mode

    def _prepare_block(
        self,
        base_cache: dict[str, Any] | None,
        chain: _ChainState | None,
        chunk: Chunk,
        clone_mode: str,
    ) -> tuple[str, dict[str, Any] | None, _BlockTrace]:
        """Return ``(text to synthesize, prompt cache, trace to fill)`` for ``chunk``.

        Chaining applies only to Voice Cloning (reference-mode cache) when ``chain`` offers a
        healthy context block of the same style; otherwise the block is independent.

        VoxCPM reads ``prompt_text + target_text`` as one string and expects the ``(style)``
        instruction at the very start. When chained, the instruction therefore moves into
        the continuation ``prompt_text`` and the target text carries none; leaving it in the
        target would put it mid-sentence and the model starts speaking it.
        """
        styled = self._styled_text(chunk, clone_mode)
        trace_text = styled if not styled or is_cjk(styled[-1]) else f"{styled} "
        trace = _BlockTrace(text=trace_text, style=chunk.style, expected_sec=estimate_sec(chunk.text))

        context = chain.context_for(chunk.style) if chain is not None and base_cache is not None else None
        if context is None:
            return styled, base_cache, trace

        chained = self.adapter.chain_cache(base_cache, context.text, context.feats)
        if chained is None:
            return styled, base_cache, trace
        trace.chained = True
        return chunk.text, chained, trace

    def _finish_block(self, trace: _BlockTrace, chain: _ChainState | None) -> None:
        """Flag blocks stopped by the length cap and hand the block to the chain state."""
        cap_sec = trace.max_patches() * PATCH_SECONDS
        if trace.samples / max(self.sample_rate, 1) >= cap_sec - PATCH_SECONDS:
            trace.capped = True
            log.warning(
                "Block hit the length cap (%.1fs for ~%.1fs of text), likely a runaway generation: %.60s",
                cap_sec,
                trace.expected_sec,
                trace.text,
            )
        if chain is not None:
            chain.record(trace)

    def synthesize(
        self,
        text: str,
        language: str = "auto",
        voice_description: str | None = None,
        reference_wav: str | Path | None = None,
        prompt_wav: str | Path | None = None,
        prompt_text: str | None = None,
        voice_id: str | None = None,
        clone_mode: Literal["controllable", "hifi"] = "controllable",
        cfg_value: float = 2.0,
        timesteps: int = 10,
        seed: int | None = None,
        speed: float = 1.0,
        output_sample_rate: int | None = None,
        return_metrics: bool = False,
        chain_context: bool | None = None,
        chain_mode: ChainMode | None = None,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
        """Synchronously synthesize speech from text using unified sentence chunking."""
        self._ensure_loaded()
        norm_lang = self._validate_language(language)
        self._validate_length(text)

        chunks = split_text(text, lang=norm_lang, default_style=voice_description)
        if not chunks:
            empty = np.empty((0,), dtype=np.float32)
            return (empty, {}) if return_metrics else empty

        # Resolve prompt cache if reference audio is provided
        cache_key = voice_id or (
            str(reference_wav)
            if reference_wav is not None
            else (str(prompt_wav) if prompt_wav is not None else None)
        )
        prompt_cache = None
        if cache_key is not None:
            prompt_cache = self.adapter.get_or_build_prompt_cache(
                cache_key=cache_key,
                reference_wav_path=reference_wav,
                prompt_wav_path=prompt_wav,
                prompt_text=prompt_text,
            )

        start_time = time.perf_counter()
        first_chunk_time: float | None = None
        chunk_intervals: list[float] = []
        last_chunk_time: float = start_time
        chunk_count = 0
        chunk_duration = 0.0
        blocks: list[tuple[np.ndarray, str]] = []

        log.info(
            "Starting synthesis (length: %d chars, %d chunks, lang: %s, timesteps: %d, speed: %.2fx)",
            len(text),
            len(chunks),
            norm_lang,
            timesteps,
            speed,
        )

        chain_enabled, mode = self._resolve_chain(chain_context, chain_mode)
        chain = _ChainState(mode, self.sample_rate) if chain_enabled else None

        def _synthesize_all_blocks() -> np.ndarray:
            nonlocal first_chunk_time, last_chunk_time, chunk_count, chunk_duration

            for chunk in chunks:
                # Re-seed per block so every block draws the same noise regardless of prior blocks
                self._apply_seed(seed)
                block_text, block_cache, trace = self._prepare_block(prompt_cache, chain, chunk, clone_mode)

                gen_kwargs: dict[str, Any] = {
                    "cfg_value": cfg_value,
                    "inference_timesteps": timesteps,
                    "max_len": trace.max_patches(),
                }
                if block_cache is not None:
                    gen_kwargs["prompt_cache"] = block_cache
                else:
                    if reference_wav is not None:
                        gen_kwargs["reference_wav_path"] = str(reference_wav)
                    if prompt_wav is not None:
                        gen_kwargs["prompt_wav_path"] = str(prompt_wav)
                        gen_kwargs["prompt_text"] = prompt_text

                block_pieces: list[np.ndarray] = []
                for audio_piece in self.adapter.generate_block(
                    block_text, collect_feats=trace.feats, **gen_kwargs
                ):
                    now = time.perf_counter()
                    chunk_count += 1
                    if first_chunk_time is None:
                        first_chunk_time = now
                    else:
                        chunk_intervals.append(now - last_chunk_time)
                    last_chunk_time = now

                    arr = np.asarray(audio_piece, dtype=np.float32)
                    if chunk_duration == 0.0 and len(arr) > 0:
                        chunk_duration = len(arr) / max(self.sample_rate, 1)
                    block_pieces.append(arr)
                    trace.samples += len(arr)

                self._finish_block(trace, chain)
                if block_pieces:
                    block_audio = np.concatenate(block_pieces, axis=-1)
                else:
                    block_audio = np.empty((0,), dtype=np.float32)

                blocks.append((block_audio, chunk.boundary_type))

            return join_blocks(
                blocks,
                sample_rate=self.sample_rate,
                output_sample_rate=output_sample_rate,
            )

        audio = safe_inference(_synthesize_all_blocks, primary_device=self._device)

        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)

        audio = apply_time_stretch(audio, speed=speed)

        end_time = time.perf_counter()
        elapsed = end_time - start_time
        ttfc = (first_chunk_time - start_time) if first_chunk_time is not None else elapsed
        avg_chunk_interval = sum(chunk_intervals) / len(chunk_intervals) if chunk_intervals else 0.0
        effective_sr = output_sample_rate or self.sample_rate
        audio_duration = float(len(audio) / max(effective_sr, 1))
        rtf = elapsed / max(audio_duration, 0.001)

        self.last_metrics = {
            "total_time_seconds": round(elapsed, 3),
            "time_to_first_chunk_seconds": round(ttfc, 3),
            "avg_chunk_interval_seconds": round(avg_chunk_interval, 3),
            "chunk_duration_seconds": round(chunk_duration, 3),
            "chunk_count": chunk_count,
            "audio_duration_seconds": round(audio_duration, 3),
            "real_time_factor": round(rtf, 2),
            "sample_rate": effective_sr,
            "text_length": len(text),
            "language": norm_lang,
            "speed": round(float(speed), 2),
            "runtime": self.runtime_info,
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
        voice_id: str | None = None,
        clone_mode: Literal["controllable", "hifi"] = "controllable",
        cfg_value: float = 2.0,
        timesteps: int = 10,
        seed: int | None = None,
        output_sample_rate: int | None = None,
        cancel_event: threading.Event | None = None,
        chunk_size: int = 4800,
        chain_context: bool | None = None,
        chain_mode: ChainMode | None = None,
    ) -> Iterator[bytes]:
        """Yield raw PCM audio bytes (int16, mono) with 2-tier tag-aware chunking."""
        self._ensure_loaded()
        norm_lang = self._validate_language(language)

        chunks = split_text(text, lang=norm_lang, default_style=voice_description)
        if not chunks:
            return

        cache_key = voice_id or (
            str(reference_wav)
            if reference_wav is not None
            else (str(prompt_wav) if prompt_wav is not None else None)
        )
        prompt_cache = None
        if cache_key is not None:
            prompt_cache = self.adapter.get_or_build_prompt_cache(
                cache_key=cache_key,
                reference_wav_path=reference_wav,
                prompt_wav_path=prompt_wav,
                prompt_text=prompt_text,
            )

        joiner = AudioJoinerStream(
            sample_rate=self.sample_rate,
            output_sample_rate=output_sample_rate,
        )

        start_time = time.perf_counter()
        first_chunk_time: float | None = None
        chunk_count = 0
        last_time = start_time
        intervals: list[float] = []
        accumulated_est_sec = 0.0
        max_sec = float(self.config.max_audio_seconds)
        out_rate = output_sample_rate or self.sample_rate
        stats = StreamStats(start_time, out_rate)
        chain_enabled, mode = self._resolve_chain(chain_context, chain_mode)
        chain = _ChainState(mode, self.sample_rate) if chain_enabled else None

        def _publish_metrics() -> None:
            elapsed = time.perf_counter() - start_time
            self.last_metrics = {
                "total_time_seconds": round(elapsed, 3),
                "time_to_first_chunk_seconds": round(first_chunk_time - start_time, 3)
                if first_chunk_time is not None
                else round(elapsed, 3),
                "avg_chunk_interval_seconds": round(sum(intervals) / len(intervals), 3) if intervals else 0.0,
                "chunk_count": chunk_count,
                "sample_rate": out_rate,
                "text_length": len(text),
                "language": norm_lang,
                "chain_context": chain_enabled,
                "chain_mode": mode,
                **stats.summary(),
                "blocks": stats.blocks,
                "runtime": self.runtime_info,
            }

        log.info(
            "Starting streaming synthesis (length: %d chars, %d chunks, lang: %s, timesteps: %d)",
            len(text),
            len(chunks),
            norm_lang,
            timesteps,
        )

        for chunk in chunks:
            if cancel_event is not None and cancel_event.is_set():
                log.info("Streaming synthesis cancelled before block generation.")
                break

            # Re-seed per block so every block draws the same noise regardless of prior blocks
            self._apply_seed(seed)

            chunk_est = estimate_sec(chunk.text)
            if accumulated_est_sec + chunk_est > max_sec:
                log.warning(
                    "Total streaming audio duration reached safety limit of %ds, stopping generation.",
                    max_sec,
                )
                break
            accumulated_est_sec += chunk_est

            block_text, block_cache, trace = self._prepare_block(prompt_cache, chain, chunk, clone_mode)

            gen_kwargs: dict[str, Any] = {
                "cfg_value": cfg_value,
                "inference_timesteps": timesteps,
                "max_len": trace.max_patches(),
            }
            if block_cache is not None:
                gen_kwargs["prompt_cache"] = block_cache
            else:
                if reference_wav is not None:
                    gen_kwargs["reference_wav_path"] = str(reference_wav)
                if prompt_wav is not None:
                    gen_kwargs["prompt_wav_path"] = str(prompt_wav)
                    gen_kwargs["prompt_text"] = prompt_text

            block_start = time.perf_counter()
            gen = self.adapter.generate_block(
                block_text, cancel_event=cancel_event, collect_feats=trace.feats, **gen_kwargs
            )
            try:
                for audio_piece in gen:
                    if cancel_event is not None and cancel_event.is_set():
                        log.info("Streaming synthesis cancelled during audio chunk iteration.")
                        _publish_metrics()
                        return

                    now = time.perf_counter()
                    chunk_count += 1
                    if first_chunk_time is None:
                        first_chunk_time = now
                        ttfc = first_chunk_time - start_time
                        log.info(
                            "First streaming audio chunk generated in %.2fs (Time to first sound)",
                            ttfc,
                        )
                    else:
                        interval = now - last_time
                        intervals.append(interval)
                    last_time = now

                    if trace.first_piece_sec is None:
                        trace.first_piece_sec = now - block_start
                    if trace.lead_samples is None:
                        voiced = np.flatnonzero(
                            np.abs(np.asarray(audio_piece).reshape(-1)) > SPEECH_AMPLITUDE
                        )
                        if voiced.size:
                            trace.lead_samples = trace.samples + int(voiced[0])
                    trace.samples += len(audio_piece)
                    out_audio = joiner.feed_chunk(audio_piece)
                    if len(out_audio) > 0:
                        pcm = audio_to_pcm_bytes(out_audio)
                        stats.add_delivery(time.perf_counter(), len(pcm))
                        yield pcm
            finally:
                gen.close()

            self._finish_block(trace, chain)
            stats.add_block(
                chained=trace.chained,
                capped=trace.capped,
                text_chars=len(chunk.text),
                audio_seconds=trace.samples / max(self.sample_rate, 1),
                first_piece_seconds=trace.first_piece_sec,
                lead_silence_seconds=None
                if trace.lead_samples is None
                else trace.lead_samples / max(self.sample_rate, 1),
            )

            # Finalize block (tail trimming, micro-fade, pause insertion)
            fin_audio = joiner.finalize_block(chunk.boundary_type)
            if len(fin_audio) > 0:
                pcm = audio_to_pcm_bytes(fin_audio)
                stats.add_delivery(time.perf_counter(), len(pcm))
                yield pcm

        _publish_metrics()

    def save_audio(self, wav: np.ndarray, output_path: str | Path) -> Path:
        """Save a generated audio array as a WAV file."""
        return save_audio_file(wav, output_path, self.sample_rate)
