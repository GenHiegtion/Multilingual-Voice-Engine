"""RunPod Serverless worker: connects RunPod jobs to the shared Voice Cloning service.

Request validation, reference audio handling, streaming and OOM recovery live in
``voice_engine.serving``. This module only loads the engine, builds the service and hands
its handler to the RunPod SDK.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Iterator
from typing import Any

import runpod

from voice_engine.core.engine import VoiceEngine
from voice_engine.core.logging import setup_logging
from voice_engine.serving import CloneService, Message

log = logging.getLogger("runpod_handler")

Handler = Callable[[dict[str, Any]], Iterator[Message]]


def replace_worker() -> None:
    """Exit immediately so RunPod replaces this worker (the GPU did not recover from an OOM)."""
    os._exit(1)


def load_engine() -> VoiceEngine:
    """Load the model and run a warmup synthesis."""
    engine = VoiceEngine.from_config()
    engine.load_model()
    engine.warmup()
    return engine


def make_handler(service: CloneService) -> Handler:
    """Return the RunPod generator handler for ``service``.

    Each yielded message is posted to the job's stream; a failure raises ServingError, which
    RunPod reports as the job error (``"<CODE>: <message>"``).
    """

    def handler(job: dict[str, Any]) -> Iterator[Message]:
        yield from service.handle(job.get("input"))

    return handler


def main() -> None:
    """Start the worker, exiting with status 1 if the engine cannot be loaded."""
    setup_logging()
    log.info("Initializing VoiceEngine for RunPod Serverless...")
    try:
        engine = load_engine()
    except Exception:
        log.exception("Engine load or warmup failed; exiting so RunPod marks the worker unhealthy")
        sys.exit(1)

    service = CloneService.from_settings(engine, on_unhealthy=replace_worker)
    log.info("Engine ready; starting RunPod Serverless worker loop")
    runpod.serverless.start({"handler": make_handler(service), "return_aggregate_stream": True})


if __name__ == "__main__":
    main()
