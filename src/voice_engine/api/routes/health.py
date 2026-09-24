"""Health and model metadata routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from voice_engine import __version__
from voice_engine.api.schemas import HealthResponse, ModelCard, ModelsResponse
from voice_engine.core.config import SUPPORTED_LANGUAGES, resolve_model_path

router = APIRouter(tags=["Health & System"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Non-blocking health check endpoint returning system status and diagnostics."""
    engine = getattr(request.app.state, "engine", None)
    device = engine.device if engine is not None else "uninitialized"
    raw_model = engine.model_name if engine is not None else "models/VoxCPM2"
    model = resolve_model_path(raw_model)
    sample_rate = engine.sample_rate if engine is not None else 48000

    return HealthResponse(
        status="healthy",
        model=model,
        device=device,
        sample_rate=sample_rate,
        supported_languages=list(SUPPORTED_LANGUAGES.keys()),
        version=__version__,
    )


@router.get("/v1/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    """OpenAI-compatible list models endpoint."""
    engine = getattr(request.app.state, "engine", None)
    model_id = engine.model_name if engine is not None else "voice-engine"

    return ModelsResponse(
        object="list",
        data=[
            ModelCard(id="voice-engine", owned_by="voice-engine"),
            ModelCard(id=model_id, owned_by="openbmb"),
        ],
    )
