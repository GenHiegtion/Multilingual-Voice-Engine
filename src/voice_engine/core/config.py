"""Configuration settings, language normalization, and model path resolution."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from voice_engine.core.exceptions import UnsupportedLanguageError

log = logging.getLogger("voice_engine.core.config")

SUPPORTED_LANGUAGES: dict[str, str] = {
    "en": "English",
    "ar": "Arabic",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "pt": "Portuguese",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def normalize_language(lang: str) -> str:
    """Normalize language code by trimming whitespace and converting to lowercase."""
    return lang.strip().lower()


def validate_language(lang: str) -> str:
    """Validate language against SUPPORTED_LANGUAGES and return normalized code.

    Accepts 'auto' for automatic multilingual synthesis or any code in SUPPORTED_LANGUAGES.

    Raises:
        UnsupportedLanguageError: If the language code is not in SUPPORTED_LANGUAGES and not 'auto'.
    """
    normalized = normalize_language(lang)
    if normalized == "auto" or normalized in SUPPORTED_LANGUAGES:
        return normalized

    valid_list = ", ".join(f"'{k}' ({v})" for k, v in SUPPORTED_LANGUAGES.items())
    raise UnsupportedLanguageError(
        f"Unsupported language: '{lang}'. Supported languages are: {valid_list}, or 'auto'."
    )


def resolve_model_path(model_identifier: str | Path = "models/voxcpm") -> str:
    """Resolve model location prioritizing local models/ directory over HuggingFace Hub.

    1. If model_identifier is a direct existing local directory or file, return it.
    2. If 'models/voxcpm' or 'models/VoxCPM2' exists, return it.
    3. If 'models/' + model_identifier exists, return it.
    4. Otherwise, return model_identifier string (allowing HuggingFace Hub reference).
    """
    raw_path = Path(model_identifier)
    if raw_path.exists():
        return str(raw_path)

    for candidate in [Path("models/voxcpm"), Path("models/VoxCPM2"), Path("models") / raw_path.name]:
        if candidate.exists():
            return str(candidate)

    return str(model_identifier)


class Settings(BaseSettings):
    """Global application settings for Voice-Engine loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_name: str = Field(
        default="models/voxcpm",
        description="Local directory under models/ or HuggingFace repo ID (e.g. openbmb/VoxCPM2)",
    )
    auto_download: bool = Field(
        default=True,
        description="Whether to automatically download model weights if not found locally",
    )
    device: str = Field(
        default="auto",
        description="Compute device: 'auto', 'mps', 'cuda', or 'cpu'",
    )
    engine_backend: Literal["pytorch", "audiocpp"] = Field(
        default="pytorch",
        description=(
            "Model runtime: 'pytorch' (VoxCPM with torch.compile) or 'audiocpp' (audio.cpp, C++/ggml; "
            "needs the voxcpm_audiocpp extension from native/, loads in seconds and never imports torch)"
        ),
    )
    audiocpp_model_path: str = Field(
        default="models/voxcpm2-gguf/VoxCPM2-GGUF/voxcpm2-orig.gguf",
        description="audio.cpp runtime: VoxCPM2 GGUF checkpoint, downloaded there when missing",
    )
    audiocpp_threads: int = Field(
        default=4,
        ge=1,
        description="audio.cpp runtime: CPU threads for ggml",
    )
    load_denoiser: bool = Field(
        default=False,
        description="Whether to load denoiser model for audio enhancement",
    )
    record_sessions: bool = Field(
        default=True,
        description="Whether to record input parameters and generated audio sessions to disk",
    )
    clone_chain_context: bool = Field(
        default=True,
        description=(
            "Voice Cloning: condition each text block on the previous block's audio "
            "to keep voice character consistent across blocks"
        ),
    )
    clone_chain_mode: Literal["anchor", "previous"] = Field(
        default="anchor",
        description=(
            "Voice Cloning chain context: 'anchor' continues every block from one fixed healthy "
            "block (no drift over long texts); 'previous' continues from the block before"
        ),
    )
    max_audio_seconds: int = Field(
        default=300,
        description="Maximum allowed duration limit for synthesized audio in seconds",
    )
    request_timeout: float = Field(
        default=120.0,
        description="Inference timeout threshold in seconds for API synthesis requests",
    )
    max_text_chars_stream: int = Field(
        default=1500,
        description="Voice Cloning service: maximum text length for a streaming request",
    )
    max_text_chars_batch: int = Field(
        default=500,
        description="Voice Cloning service: maximum text length for a whole-file request",
    )
    ref_cache_max: int = Field(
        default=32,
        description="Voice Cloning service: normalized reference clips kept on disk (LRU)",
    )
    output_dir: Path = Field(
        default=Path("./outputs"),
        description="Directory for saving output audio files",
    )
    api_host: str = Field(
        default="0.0.0.0",
        description="Host address to bind REST API server",
    )
    api_port: int = Field(
        default=8000,
        description="Port number to bind REST API server",
    )
    ui_enabled: bool = Field(
        default=True,
        description="Whether to mount interactive Gradio Web UI on server root",
    )
    ui_host: str = Field(
        default="127.0.0.1",
        description="Host address for standalone Gradio Web UI",
    )
    ui_port: int = Field(
        default=7860,
        description="Port number for standalone Gradio Web UI",
    )

    languages: ClassVar[dict[str, str]] = SUPPORTED_LANGUAGES


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance loaded from environment variables or .env."""
    return Settings()
