"""Pytest fixtures and mock objects for Voice-Engine tests."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voice_engine.api.app import create_app
from voice_engine.core.config import Settings
from voice_engine.core.engine import VoiceEngine


class MockVoxCPM:
    """Mock implementation of VoxCPM for fast, deterministic unit testing."""

    sample_rate: int = 48000

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> MockVoxCPM:
        return cls(**kwargs)

    def generate(self, *args: Any, **kwargs: Any) -> np.ndarray:
        # Return 1 second of 440Hz sine wave as float32
        t = np.linspace(0, 1.0, self.sample_rate, endpoint=False, dtype=np.float32)
        sine = 0.5 * np.sin(2 * np.pi * 440 * t)
        return sine

    def generate_streaming(self, *args: Any, **kwargs: Any) -> Generator[np.ndarray, None, None]:
        return self._generate(*args, streaming=True, **kwargs)

    def _generate(
        self, *args: Any, streaming: bool = False, **kwargs: Any
    ) -> Generator[np.ndarray, None, None]:
        if streaming:
            # Yield 3 chunks of 4800 samples each
            for _ in range(3):
                chunk = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.1, 4800, dtype=np.float32))
                yield chunk
        else:
            yield self.generate(*args, **kwargs)


@pytest.fixture
def mock_voxcpm(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Mock VoxCPM.from_pretrained to avoid downloading 2B weights in unit tests."""
    mock = MagicMock(side_effect=lambda *args, **kwargs: MockVoxCPM(**kwargs))
    monkeypatch.setattr("voxcpm.VoxCPM.from_pretrained", mock)
    return mock


@pytest.fixture
def test_settings(tmp_path: Any) -> Settings:
    """Test configuration using temporary directory and CPU device."""
    return Settings(
        model_name="mock/VoxCPM2",
        device="cpu",
        max_audio_seconds=30,
        # Generous: librosa's first time_stretch JIT-compiles with numba, slow on a cold CI runner
        request_timeout=60.0,
        output_dir=tmp_path / "outputs",
        ui_enabled=False,
    )


@pytest.fixture
def test_engine(mock_voxcpm: MagicMock, test_settings: Settings) -> VoiceEngine:
    """Initialized VoiceEngine engine with mocked VoxCPM."""
    engine = VoiceEngine.from_config(test_settings)
    engine._voxcpm = MockVoxCPM()
    return engine


@pytest.fixture
def api_client(test_engine: VoiceEngine, test_settings: Settings) -> Generator[TestClient, None, None]:
    """TestClient for FastAPI app with injected test engine."""
    app = create_app(engine=test_engine, config=test_settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def isolate_recorder_dirs(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate inputs/ and outputs/ recording directories to temp directory during testing."""
    fake_inputs = tmp_path / "inputs"
    fake_outputs = tmp_path / "outputs"
    monkeypatch.setattr(
        "voice_engine.core.recorder.get_records_base_dirs",
        lambda: (fake_inputs, fake_outputs),
    )
