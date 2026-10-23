"""Interactive Gradio Web UI for Voice-Engine in English."""

from __future__ import annotations

from typing import Any

from voice_engine.core.config import (
    SUPPORTED_LANGUAGES,
    Settings,
    get_settings,
)
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.logging import setup_logging
from voice_engine.ui.tabs import (
    build_settings_tab,
    build_tts_tab,
    build_ultimate_clone_tab,
    build_voice_clone_tab,
    build_voice_design_tab,
    format_audio_for_gradio,
)

LANG_CHOICES = [("auto - Auto Detect / Multilingual", "auto")] + [
    (f"{code} - {name}", code) for code, name in SUPPORTED_LANGUAGES.items()
]


def create_ui(engine: VoiceEngine | None = None, config: Settings | None = None) -> Any:
    """Construct the Gradio Blocks UI interface."""
    import gradio as gr

    cfg = config or get_settings()
    current_engine = engine or VoiceEngine.from_config(cfg)

    with gr.Blocks(title="Voice-Engine Studio") as demo:
        gr.Markdown(
            """
            <div style="text-align: center; margin-bottom: 1.5rem;">
                <h1>🎙️ Voice-Engine Studio</h1>
                <p>Multilingual 48kHz Studio Text-to-Speech powered by VoxCPM2</p>
            </div>
            """
        )

        with gr.Tabs():
            build_tts_tab(current_engine, LANG_CHOICES)
            build_voice_design_tab(current_engine, LANG_CHOICES)
            build_voice_clone_tab(current_engine, LANG_CHOICES)
            build_ultimate_clone_tab(current_engine, LANG_CHOICES)
            build_settings_tab(cfg, current_engine)

    return demo


def run_ui(
    host: str | None = None,
    port: int | None = None,
    share: bool = False,
    config: Settings | None = None,
) -> None:
    """Launch the standalone interactive Gradio Web UI.

    Args:
        host: Optional host IP to bind (defaults to Settings.ui_host).
        port: Optional port number to bind (defaults to Settings.ui_port).
        share: Whether to create a public Gradio shareable link.
        config: Optional pre-configured Settings instance.
    """
    from rich.console import Console

    setup_logging()
    cfg = config or get_settings()
    bind_host = host or cfg.ui_host
    bind_port = port or cfg.ui_port

    console = Console()
    console.print(
        f"[bold cyan]Launching standalone Voice-Engine Web UI on "
        f"http://{bind_host}:{bind_port}...[/bold cyan]"
    )
    ui = create_ui(config=cfg)
    ui.launch(server_name=bind_host, server_port=bind_port, share=share)


__all__ = ["create_ui", "run_ui", "format_audio_for_gradio", "LANG_CHOICES"]
