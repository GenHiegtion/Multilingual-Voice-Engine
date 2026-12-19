"""Cold start measurement against a fake backend."""

from __future__ import annotations

import numpy as np

from eval.backends.base import AudioArrival, SynthesisJob, SynthesisResult
from eval.cold_start import measure


class FakeBackend:
    name = "fake"

    def __init__(self, first_audio: list[float]) -> None:
        self._first_audio = iter(first_audio)

    def synthesize(self, job: SynthesisJob) -> SynthesisResult:
        at = next(self._first_audio)
        return SynthesisResult(
            audio=np.zeros(48000, dtype=np.float32),
            sample_rate=48000,
            arrivals=[AudioArrival(at, 1.0)],
            total_seconds=at + 0.1,
        )

    def close(self) -> None: ...


def test_measure_separates_cold_start_and_flags_warm_containers() -> None:
    waits: list[float] = []
    backend = FakeBackend([20.5, 0.5, 0.6, 0.5])
    rows = measure(backend, SynthesisJob("a", "b"), runs=2, idle_seconds=120, sleep=waits.append)

    assert waits == [120, 120]
    assert [(r["cold_start_s"], r["was_cold"]) for r in rows] == [(20.0, True), (0.1, False)]
    assert rows[0]["warm_rtf"] == 0.6
