"""Pydantic schemas for Voice-Engine API requests and responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

LANGUAGE_FIELD_DESCRIPTION = (
    "Text segmentation hint: selects the sentence-splitting rules (punctuation and abbreviations). "
    "It is not sent to the model, which detects the language from the text itself. "
    "'auto' (default) works for every language the model supports; "
    "en, vi, zh, fr, es, pt, hi, ar apply that language's rules only."
)


class TTSRequest(BaseModel):
    """OpenAI-compatible Text-to-Speech synthesis request."""

    model: str = Field(
        default="voice-engine",
        description="The TTS model identifier to use",
    )
    input: str = Field(
        ...,
        description="The text content to synthesize into speech",
        min_length=1,
    )
    voice: str = Field(
        default="alloy",
        description="Voice descriptor or predefined voice name",
    )
    response_format: Literal["wav", "pcm"] = Field(
        default="wav",
        description="Audio format of the response",
    )
    speed: float = Field(
        default=1.0,
        description="Speech rate speed modifier (reserved for OpenAI compatibility)",
    )
    language: str = Field(
        default="auto",
        description=LANGUAGE_FIELD_DESCRIPTION,
    )
    stream: bool = Field(
        default=False,
        description="Whether to stream raw PCM audio chunks",
    )
    cfg_value: float = Field(
        default=2.0,
        description="Classifier-Free Guidance strength",
    )
    timesteps: int = Field(
        default=10,
        description="Number of diffusion inference timesteps",
    )
    seed: int | None = Field(
        default=None,
        description="Optional seed for deterministic generation",
    )


class VoiceDesignRequest(BaseModel):
    """Request schema for text-guided Voice Design synthesis."""

    text: str = Field(
        ...,
        description="Text content to speak",
        min_length=1,
    )
    voice_description: str = Field(
        ...,
        description="Natural language description of the target voice (e.g. 'A calm elderly male voice')",
        min_length=1,
    )
    language: str = Field(
        default="auto",
        description=LANGUAGE_FIELD_DESCRIPTION,
    )
    cfg_value: float = Field(
        default=2.0,
        description="CFG strength",
    )
    timesteps: int = Field(
        default=10,
        description="Diffusion timesteps",
    )
    seed: int | None = Field(
        default=None,
        description="Optional random seed",
    )
    speed: float = Field(
        default=1.0,
        ge=0.25,
        le=4.0,
        description="Speech rate speed modifier",
    )
    stream: bool = Field(
        default=False,
        description="Whether to stream raw PCM audio chunks",
    )


class BatchTTSRequest(BaseModel):
    """Request schema for batch text synthesis."""

    texts: list[str] = Field(
        ...,
        description="List of text strings to synthesize",
        min_length=1,
    )
    voice_description: str | None = Field(
        default=None,
        description="Optional voice description applied to all items",
    )
    language: str = Field(
        default="auto",
        description=LANGUAGE_FIELD_DESCRIPTION,
    )
    cfg_value: float = Field(
        default=2.0,
    )
    timesteps: int = Field(
        default=10,
    )


class BatchItemResult(BaseModel):
    """Result for a single batch item."""

    index: int
    text: str
    status: str
    audio_base64: str | None = None
    error: str | None = None


class BatchTTSResponse(BaseModel):
    """Response containing all batch synthesis results."""

    total: int
    successful: int
    results: list[BatchItemResult]


class HealthResponse(BaseModel):
    """Health check diagnostic response."""

    status: Literal["healthy", "degraded", "unhealthy"] = "healthy"
    model: str
    device: str
    sample_rate: int
    supported_languages: list[str]
    version: str


class ModelCard(BaseModel):
    """OpenAI-compatible model descriptor."""

    id: str
    object: str = "model"
    created: int = 1710000000
    owned_by: str = "voice-engine"


class ModelsResponse(BaseModel):
    """OpenAI-compatible list of available models."""

    object: str = "list"
    data: list[ModelCard]
