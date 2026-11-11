"""Fixtures for the Voice Cloning service tests: a mocked engine and synthetic reference clips."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.serving.helpers import make_wav_base64


@pytest.fixture
def wav_b64() -> str:
    """A valid two-second reference clip."""
    return make_wav_base64()


@pytest.fixture
def mock_engine() -> MagicMock:
    """A VoiceEngine stand-in that streams two float chunks and returns a short clip."""
    engine = MagicMock()
    engine.sample_rate = 48000
    engine.last_metrics = {"total_time_seconds": 0.1, "real_time_factor": 0.05}

    def synthesize_streaming(**kwargs: Any) -> Iterator[np.ndarray]:
        yield np.full(2400, 0.2, dtype=np.float32)
        yield np.full(2400, -0.2, dtype=np.float32)

    engine.synthesize_streaming.side_effect = synthesize_streaming
    engine.synthesize.return_value = np.full(4800, 0.1, dtype=np.float32)
    return engine
