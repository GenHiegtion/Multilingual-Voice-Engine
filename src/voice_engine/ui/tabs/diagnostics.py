"""System settings and hardware diagnostics tab builder for Voice-Engine Studio UI."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voice_engine.core.config import Settings, resolve_model_path
from voice_engine.core.device import resolve_device, resolve_optimize

if TYPE_CHECKING:
    from voice_engine.core.engine import VoiceEngine


def build_settings_tab(cfg: Settings, engine: VoiceEngine) -> None:
    """Construct Tab 5: Settings & Diagnostics."""
    import gradio as gr

    dev = resolve_device(cfg.device)
    opt = resolve_optimize(dev)
    resolved_model = resolve_model_path(cfg.model_name)
    is_local = Path(resolved_model).exists()
    model_status = "**(Local Checkpoint)**" if is_local else "(HuggingFace Hub)"

    with gr.Tab("⚙️ Settings & Info"):
        gr.Markdown(
            f"""
            ### 💻 System & Model Status
            - **Configured Model:** `{cfg.model_name}`
            - **Resolved Model Path:** `{resolved_model}` {model_status}
            - **Configured Device:** `{cfg.device}`
            - **Resolved Device:** `{dev}`
            - **Torch Compile (optimize):** `{opt}` *(MPS/CPU: False, CUDA: True)*
            - **Sample Rate:** `{engine.sample_rate} Hz`
            - **Max Audio Limit:** `{cfg.max_audio_seconds}s`
            - **Request Timeout:** `{cfg.request_timeout}s`

            ### 🌐 Languages
            The model detects the language from the text and supports 30 languages.
            The language setting only selects the sentence-splitting rules:
            `auto` (all rules combined, any language), `vi` (Vietnamese), `en` (English),
            `zh` (Chinese), `fr` (French), `es` (Spanish), `pt` (Portuguese),
            `hi` (Hindi), `ar` (Arabic)
            """
        )


# Alias for backward compatibility
build_info_tab = build_settings_tab
