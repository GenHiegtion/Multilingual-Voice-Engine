"""FastAPI application factory, lifecycle, and exception handlers for Voice-Engine."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from voice_engine import __version__
from voice_engine.api.routes import health, tts, voice
from voice_engine.core.config import Settings, get_settings
from voice_engine.core.device import MPSRuntimeError
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import (
    AudioTooLongError,
    InferenceTimeoutError,
    UnsupportedLanguageError,
    VoiceEngineError,
)
from voice_engine.core.logging import setup_logging

log = logging.getLogger("voice_engine.api")


def create_app(
    engine: VoiceEngine | None = None,
    config: Settings | None = None,
    with_ui: bool | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Args:
        engine: Optional pre-configured VoiceEngine engine instance.
        config: Optional application settings override.
        with_ui: If True, mounts interactive Gradio Web UI on '/' sharing the same engine.
                 If None, uses config.ui_enabled.
    """
    setup_logging()
    cfg = config or get_settings()
    enable_ui = cfg.ui_enabled if with_ui is None else with_ui
    shared_engine = engine or (VoiceEngine.from_config(cfg) if enable_ui else None)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        log.info("Starting Voice-Engine API server...")
        if not hasattr(app_instance.state, "engine") or app_instance.state.engine is None:
            app_instance.state.engine = shared_engine or engine or VoiceEngine.from_config(cfg)
        if not hasattr(app_instance.state, "inference_lock") or app_instance.state.inference_lock is None:
            app_instance.state.inference_lock = asyncio.Lock()

        # Pre-warm model so subsequent user requests are fast and responsive. A failed warm-up
        # is not fatal here: the server stays up so the error shows on the first request.
        try:
            app_instance.state.engine.warmup()
        except Exception:
            log.warning("Server startup warmup failed (non-fatal, serving anyway)", exc_info=True)

        yield
        log.info("Shutting down Voice-Engine API server.")

    app = FastAPI(
        title="Voice-Engine API",
        description="High-performance multilingual Text-to-Speech API powered by VoxCPM2",
        version=__version__,
        lifespan=lifespan,
    )

    # HTTP Request Timing Middleware
    @app.middleware("http")
    async def log_request_timing(request: Request, call_next):
        start_time = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start_time
        path = request.url.path
        if not path.startswith(("/assets", "/static", "/favicon")):
            log.info("%s %s %d (%.2fs)", request.method, path, response.status_code, duration)
        return response

    # Enable CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Attach engine if already provided
    if shared_engine is not None:
        app.state.engine = shared_engine
    elif engine is not None:
        app.state.engine = engine

    # Exception Handlers
    @app.exception_handler(UnsupportedLanguageError)
    async def handle_unsupported_language(_: Request, exc: UnsupportedLanguageError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "error_type": "UnsupportedLanguageError"},
        )

    @app.exception_handler(AudioTooLongError)
    async def handle_audio_too_long(_: Request, exc: AudioTooLongError) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={"detail": str(exc), "error_type": "AudioTooLongError"},
        )

    @app.exception_handler(InferenceTimeoutError)
    async def handle_inference_timeout(_: Request, exc: InferenceTimeoutError) -> JSONResponse:
        return JSONResponse(
            status_code=408,
            content={"detail": str(exc), "error_type": "InferenceTimeoutError"},
        )

    @app.exception_handler(MPSRuntimeError)
    async def handle_mps_runtime_error(_: Request, exc: MPSRuntimeError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc), "error_type": "MPSRuntimeError"},
        )

    @app.exception_handler(VoiceEngineError)
    async def handle_voice_engine_error(_: Request, exc: VoiceEngineError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": str(exc), "error_type": "VoiceEngineError"},
        )

    # Register Routers
    app.include_router(health.router)
    app.include_router(tts.router)
    app.include_router(voice.router)

    # Mount Gradio Web UI at root '/' if requested
    if enable_ui:
        import gradio as gr

        from voice_engine.ui.app import create_ui

        ui = create_ui(engine=shared_engine, config=cfg)
        app = gr.mount_gradio_app(app, ui, path="/")

    return app


app = create_app()
