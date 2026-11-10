"""Metric sanity checks on synthetic audio."""

from __future__ import annotations

import numpy as np
import pytest

from eval.backends.base import AudioArrival
from eval.metrics import audio_metrics, block_metrics, spoken_chars, stream_metrics

SR = 16000


def _tone(seconds: float, freq: float = 220.0, gain: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (gain * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_spoken_chars_ignores_style_and_tags() -> None:
    assert spoken_chars("(speaking fast) Xin chào! [laughing]  Vui quá.") == len("Xin chào! Vui quá.")


def test_steady_tone_has_no_drift() -> None:
    m = audio_metrics(_tone(30), SR, pitch=False)
    assert m["duration_s"] == 30.0
    assert abs(m["rms_drift_db"]) < 0.1
    assert m["clipped_samples"] == 0


def test_rising_loudness_is_reported_as_positive_drift() -> None:
    y = _tone(30) * np.linspace(0.25, 1.0, 30 * SR, dtype=np.float32)
    assert audio_metrics(y, SR, pitch=False)["rms_drift_db"] > 6


def test_short_audio_has_no_drift_value() -> None:
    m = audio_metrics(_tone(4), SR, pitch=False)
    assert m["rms_drift_db"] is None
    assert m["rms_spread_db"] is None


def test_clipping_is_counted() -> None:
    y = _tone(2, gain=1.5).clip(-1, 1)
    assert audio_metrics(y, SR, pitch=False)["clipped_samples"] > 0


def test_patches_per_char_uses_spoken_text() -> None:
    m = audio_metrics(_tone(3.2), SR, text="[sigh] abcdefghij", pitch=False)
    assert m["patches_per_char"] == pytest.approx(3.2 / 0.16 / 10)


def test_pitch_of_a_tone() -> None:
    m = audio_metrics(_tone(12, freq=220.0), SR, pitch=True)
    assert m["f0_median_hz"] == pytest.approx(220.0, rel=0.03)
    assert m["f0_range_st"] < 0.5


def test_stream_without_gaps_never_stalls() -> None:
    arrivals = [AudioArrival(1.0, 2.0), AudioArrival(2.5, 2.0), AudioArrival(4.0, 2.0)]
    assert stream_metrics(arrivals) == {"first_audio_s": 1.0, "stalls": 0, "stall_seconds": 0.0}


def test_late_chunk_counts_as_stall() -> None:
    arrivals = [AudioArrival(1.0, 1.0), AudioArrival(3.5, 1.0), AudioArrival(4.0, 1.0)]
    m = stream_metrics(arrivals)
    assert m["stalls"] == 1
    assert m["stall_seconds"] == pytest.approx(1.5)


def test_block_metrics_summary() -> None:
    server = {"blocks": [{"chained": False, "audio_seconds": 1.1}, {"chained": True, "audio_seconds": 9.2}]}
    assert block_metrics(server) == {"blocks": 2, "chained_blocks": 1, "max_block_s": 9.2}
    assert block_metrics({}) == {}
