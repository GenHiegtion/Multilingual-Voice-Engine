"""Acoustic boundary joining, silence trimming, and stateful streaming resampling."""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np

log = logging.getLogger("voice_engine.core.audio_joiner")

__all__ = [
    "DEFAULT_PAUSE_MS",
    "AudioJoinerStream",
    "apply_micro_fade",
    "join_blocks",
    "trim_silence",
]

# Default pause durations in milliseconds
DEFAULT_PAUSE_MS: dict[str, float] = {
    "soft": 100.0,
    "sentence": 200.0,
    "paragraph": 350.0,
    "end": 0.0,
}


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    pad_ms: float = 25.0,
    threshold: float = 0.005,
) -> np.ndarray:
    """Trim leading and trailing silence with safety acoustic padding.

    Preserves 20-30ms padding to protect unvoiced consonants (s, x, ph, t).
    """
    if len(audio) == 0:
        return audio

    abs_audio = np.abs(audio)
    non_silent = np.where(abs_audio > threshold)[0]
    if len(non_silent) == 0:
        return np.empty((0,), dtype=np.float32)

    pad_samples = int(sample_rate * (pad_ms / 1000.0))
    start_idx = max(0, non_silent[0] - pad_samples)
    end_idx = min(len(audio), non_silent[-1] + pad_samples + 1)
    return audio[start_idx:end_idx]


def apply_micro_fade(
    audio: np.ndarray,
    sample_rate: int,
    fade_ms: float = 5.0,
    fade_in: bool = True,
    fade_out: bool = True,
) -> np.ndarray:
    """Apply short linear fades (5-10ms) to eliminate boundary clicks and pops."""
    n = len(audio)
    if n == 0:
        return audio

    fade_samples = int(sample_rate * (fade_ms / 1000.0))
    if fade_samples <= 0:
        return audio

    out = audio.copy()
    actual_fade = min(fade_samples, n // 2)
    if actual_fade <= 0:
        return out

    if fade_in:
        fade_in_curve = np.linspace(0.0, 1.0, actual_fade, dtype=np.float32)
        out[:actual_fade] *= fade_in_curve

    if fade_out:
        fade_out_curve = np.linspace(1.0, 0.0, actual_fade, dtype=np.float32)
        out[-actual_fade:] *= fade_out_curve

    return out


class AudioJoinerStream:
    """Streaming audio stitcher managing tail buffer, micro-fades, pauses, and resampling."""

    def __init__(
        self,
        sample_rate: int,
        output_sample_rate: int | None = None,
        tail_buffer_ms: float = 200.0,
        pad_ms: float = 25.0,
        fade_ms: float = 5.0,
        pause_ms: dict[str, float] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate or sample_rate
        self.tail_buffer_samples = int(self.sample_rate * (tail_buffer_ms / 1000.0))
        self.pad_ms = pad_ms
        self.fade_ms = fade_ms
        self.pause_ms = pause_ms or DEFAULT_PAUSE_MS

        self._block_buffer: list[np.ndarray] = []
        self._block_started: bool = False
        self._is_first_block: bool = True

        # Initialize soxr streaming resampler if resampling is requested
        self._resampler: Any | None = None
        if self.output_sample_rate != self.sample_rate:
            import soxr

            self._resampler = soxr.ResampleStream(
                in_rate=self.sample_rate,
                out_rate=self.output_sample_rate,
                num_channels=1,
                dtype="float32",
                quality="HQ",
            )

    def _resample(self, audio: np.ndarray, is_last: bool = False) -> np.ndarray:
        """Resample audio chunk via stateful stream or passthrough."""
        if len(audio) == 0 and not is_last:
            return np.empty((0,), dtype=np.float32)

        if self._resampler is not None:
            inp = np.asarray(audio, dtype=np.float32)
            res = self._resampler.resample_chunk(inp, last=is_last)
            return np.asarray(res, dtype=np.float32)
        return audio

    def feed_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Feed an audio chunk belonging to the current block.

        Buffers the tail (200ms) to ensure smooth cross-block boundary trimming.
        """
        arr = np.asarray(chunk, dtype=np.float32)
        if len(arr) == 0:
            return np.empty((0,), dtype=np.float32)

        self._block_buffer.append(arr)
        total_buffered = sum(len(c) for c in self._block_buffer)

        # Handle leading silence trimming once enough audio is buffered
        if not self._block_started:
            pad_samples = int(self.sample_rate * (self.pad_ms / 1000.0))
            accum = np.concatenate(self._block_buffer, axis=0)
            abs_accum = np.abs(accum)
            non_silent = np.where(abs_accum > 0.005)[0]

            if len(non_silent) > 0:
                first_idx = max(0, non_silent[0] - pad_samples)
                trimmed_lead = accum[first_idx:]
                faded_lead = apply_micro_fade(
                    trimmed_lead,
                    self.sample_rate,
                    fade_ms=self.fade_ms,
                    fade_in=True,
                    fade_out=False,
                )
                self._block_buffer = [faded_lead]
                self._block_started = True
                total_buffered = len(faded_lead)
            elif total_buffered > self.tail_buffer_samples + pad_samples:
                # Keep only tail buffer
                self._block_buffer = [accum[-pad_samples:]]
                return np.empty((0,), dtype=np.float32)
            else:
                return np.empty((0,), dtype=np.float32)

        # Retain tail_buffer_samples in buffer, yield everything preceding it
        if total_buffered > self.tail_buffer_samples:
            accum = np.concatenate(self._block_buffer, axis=0)
            yield_len = total_buffered - self.tail_buffer_samples
            to_yield = accum[:yield_len]
            self._block_buffer = [accum[yield_len:]]
            return self._resample(to_yield, is_last=False)

        return np.empty((0,), dtype=np.float32)

    def finalize_block(
        self,
        boundary_type: Literal["soft", "sentence", "paragraph", "end"],
    ) -> np.ndarray:
        """Finalize current block: trim tail silence, fade-out, insert pause, and flush."""
        if not self._block_buffer:
            if boundary_type == "end" and self._resampler is not None:
                return self._resample(np.empty((0,), dtype=np.float32), is_last=True)
            return np.empty((0,), dtype=np.float32)

        tail_audio = np.concatenate(self._block_buffer, axis=0)
        self._block_buffer.clear()
        self._block_started = False
        self._is_first_block = False

        # Trim trailing silence with safety pad
        trimmed_tail = trim_silence(tail_audio, self.sample_rate, pad_ms=self.pad_ms)
        if len(trimmed_tail) > 0:
            tail_faded = apply_micro_fade(
                trimmed_tail,
                self.sample_rate,
                fade_ms=self.fade_ms,
                fade_in=False,
                fade_out=True,
            )
        else:
            tail_faded = tail_audio  # Preserve signal if all under threshold

        # Generate boundary pause (silence array)
        pause_duration_ms = self.pause_ms.get(boundary_type, 0.0)
        pause_samples = int(self.sample_rate * (pause_duration_ms / 1000.0))
        if pause_samples > 0 and boundary_type != "end":
            pause_audio = np.zeros(pause_samples, dtype=np.float32)
            combined = np.concatenate([tail_faded, pause_audio], axis=0)
        else:
            combined = tail_faded

        is_last = boundary_type == "end"
        return self._resample(combined, is_last=is_last)


def join_blocks(
    blocks: list[tuple[np.ndarray, str]],
    sample_rate: int,
    output_sample_rate: int | None = None,
    pause_ms: dict[str, float] | None = None,
) -> np.ndarray:
    """Concatenate synthesized speech blocks with boundary pauses and smoothing."""
    if not blocks:
        return np.empty((0,), dtype=np.float32)

    pauses = pause_ms or DEFAULT_PAUSE_MS
    joiner = AudioJoinerStream(
        sample_rate=sample_rate,
        output_sample_rate=output_sample_rate,
        pause_ms=pauses,
    )

    outputs: list[np.ndarray] = []
    n = len(blocks)

    for i, (audio, b_type) in enumerate(blocks):
        b = "end" if i == n - 1 else b_type
        # Feed chunk
        if len(audio) > 0:
            out_chunk = joiner.feed_chunk(audio)
            if len(out_chunk) > 0:
                outputs.append(out_chunk)

        # Finalize block
        fin_chunk = joiner.finalize_block(b)  # type: ignore[arg-type]
        if len(fin_chunk) > 0:
            outputs.append(fin_chunk)

    if not outputs:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(outputs, axis=0)
