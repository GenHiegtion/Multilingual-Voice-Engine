"""Backend-neutral request and result types shared by every deployment target."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


class BackendError(RuntimeError):
    """A synthesis request failed on the backend or in transport."""


@dataclass(frozen=True)
class SynthesisJob:
    """One synthesis request, independent of how a backend transports it."""

    text: str
    ref_audio_base64: str
    language: str = "auto"
    prompt_text: str | None = None
    seed: int | None = None
    stream: bool = True
    # Extra request fields passed through unchanged (timesteps, cfg_value, future A/B knobs)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioArrival:
    """When a piece of audio reached the client, measured from job submission."""

    at_seconds: float
    audio_seconds: float


@dataclass
class SynthesisResult:
    """Decoded audio plus everything the backend and client measured about the request."""

    audio: np.ndarray
    sample_rate: int
    job_id: str | None = None
    server_metrics: dict[str, Any] = field(default_factory=dict)
    arrivals: list[AudioArrival] = field(default_factory=list)
    total_seconds: float = 0.0


class Backend(Protocol):
    """A deployment target that turns a SynthesisJob into audio."""

    name: str

    def synthesize(self, job: SynthesisJob) -> SynthesisResult: ...

    def close(self) -> None: ...
