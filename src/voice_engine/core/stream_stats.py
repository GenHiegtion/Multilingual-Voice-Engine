"""Server-side delivery metrics for streamed audio: pacing, underruns and needed pre-buffer."""

from __future__ import annotations

from typing import Any

__all__ = ["StreamStats"]

_BYTES_PER_SAMPLE = 2  # int16 mono PCM


class StreamStats:
    """Records when each PCM chunk leaves the engine and what a real-time listener would hear.

    The listener model assumes audio is played back at its natural rate starting at the first
    chunk, with no pre-buffer and zero network delay. It therefore measures only what the
    engine itself can control: whether generation keeps ahead of playback.
    """

    def __init__(self, start: float, sample_rate: int) -> None:
        self._start = start
        self._sample_rate = max(sample_rate, 1)
        self._events: list[tuple[float, float]] = []  # (seconds since start, chunk duration)
        self.blocks: list[dict[str, Any]] = []

    def add_delivery(self, now: float, nbytes: int) -> None:
        """Record a PCM chunk of ``nbytes`` bytes emitted at time ``now``."""
        duration = nbytes / _BYTES_PER_SAMPLE / self._sample_rate
        self._events.append((now - self._start, duration))

    def add_block(
        self,
        *,
        chained: bool,
        audio_seconds: float,
        first_piece_seconds: float | None,
        lead_silence_seconds: float | None,
        capped: bool = False,
        text_chars: int | None = None,
    ) -> None:
        """Record per-block generation details."""
        self.blocks.append(
            {
                "chained": chained,
                "audio_seconds": round(audio_seconds, 2),
                "first_piece_seconds": None if first_piece_seconds is None else round(first_piece_seconds, 2),
                "lead_silence_seconds": None
                if lead_silence_seconds is None
                else round(lead_silence_seconds, 2),
                "capped": capped,
                "text_chars": text_chars,
            }
        )

    def summary(self) -> dict[str, Any]:
        """Return delivery metrics, or an empty dict if nothing was delivered."""
        if not self._events:
            return {}

        audio = sum(d for _, d in self._events)
        first_t = self._events[0][0]
        elapsed = self._events[-1][0]

        max_gap = 0.0
        underruns = 0
        underrun_seconds = 0.0
        prebuffer_needed = 0.0
        played = 0.0  # audio duration delivered before the current chunk
        play_end = first_t
        prev_t = first_t

        for i, (t, d) in enumerate(self._events):
            if i > 0:
                max_gap = max(max_gap, t - prev_t)
                if t > play_end:
                    underruns += 1
                    underrun_seconds += t - play_end
                    play_end = t
            play_end += d
            # Start-up delay needed so this chunk arrives before its playback position
            prebuffer_needed = max(prebuffer_needed, t - first_t - played)
            played += d
            prev_t = t

        return {
            "audio_duration_seconds": round(audio, 3),
            "time_to_first_audio_seconds": round(first_t, 3),
            "real_time_factor": round(elapsed / max(audio, 0.001), 2),
            "max_delivery_gap_seconds": round(max_gap, 3),
            "underrun_count": underruns,
            "underrun_seconds": round(underrun_seconds, 3),
            "min_prebuffer_seconds": round(prebuffer_needed, 3),
            "delivered_chunks": len(self._events),
        }
