"""Unit tests for server-side streaming delivery metrics."""

from __future__ import annotations

import pytest

from voice_engine.core.stream_stats import StreamStats

SR = 100


def _bytes(seconds: float) -> int:
    return int(seconds * SR * 2)


def test_empty_stats() -> None:
    assert StreamStats(0.0, SR).summary() == {}


def test_steady_delivery_has_no_underrun() -> None:
    stats = StreamStats(0.0, SR)
    for t in (0.5, 0.6, 0.7, 0.8):
        stats.add_delivery(t, _bytes(1.0))
    summary = stats.summary()
    assert summary["underrun_count"] == 0
    assert summary["min_prebuffer_seconds"] == 0.0
    assert summary["time_to_first_audio_seconds"] == 0.5
    assert summary["audio_duration_seconds"] == pytest.approx(4.0)


def test_late_chunk_counts_as_underrun_and_sets_prebuffer() -> None:
    stats = StreamStats(0.0, SR)
    # 1s chunks arriving at t = 0, 0.5, 2.5, 3.0: playback runs dry between t=2 and t=2.5
    for t in (0.0, 0.5, 2.5, 3.0):
        stats.add_delivery(t, _bytes(1.0))
    summary = stats.summary()
    assert summary["underrun_count"] == 1
    assert summary["underrun_seconds"] == pytest.approx(0.5)
    assert summary["max_delivery_gap_seconds"] == pytest.approx(2.0)
    assert summary["min_prebuffer_seconds"] == pytest.approx(0.5)


def test_block_details_are_recorded() -> None:
    stats = StreamStats(0.0, SR)
    stats.add_block(chained=True, audio_seconds=4.321, first_piece_seconds=0.8, lead_silence_seconds=None)
    assert stats.blocks == [
        {
            "chained": True,
            "audio_seconds": 4.32,
            "first_piece_seconds": 0.8,
            "lead_silence_seconds": None,
            "capped": False,
            "text_chars": None,
        }
    ]
