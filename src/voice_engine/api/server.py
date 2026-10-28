"""Server runner module for Voice-Engine ASGI server."""

from __future__ import annotations

import logging

import uvicorn
from rich.console import Console
from rich.panel import Panel

from voice_engine.api.app import create_app
from voice_engine.core.config import Settings, get_settings
from voice_engine.core.logging import setup_logging

log = logging.getLogger("voice_engine.api.server")
console = Console()


def run_server(
    host: str | None = None,
    port: int | None = None,
    reload: bool = False,
    with_ui: bool = True,
    config: Settings | None = None,
) -> None:
    """Start the Voice-Engine unified server (FastAPI REST API + Gradio Web UI).

    Args:
        host: Optional host IP to bind (defaults to Settings.api_host).
        port: Optional port number to bind (defaults to Settings.api_port).
        reload: Whether to enable uvicorn hot-reloading for development.
        with_ui: Whether to mount interactive Gradio Web UI on '/'.
        config: Optional pre-configured Settings instance.
    """
    setup_logging()
    cfg = config or get_settings()
    bind_host = host or cfg.api_host
    bind_port = port or cfg.api_port

    display_host = "localhost" if bind_host in ("0.0.0.0", "::") else bind_host
    ui_label = (
        f"[bold green]http://{display_host}:{bind_port}/[/bold green]"
        if with_ui
        else "[dim]Disabled (Headless API mode)[/dim]"
    )

    console.print(
        Panel.fit(
            f"[bold cyan]Starting Voice-Engine Server[/bold cyan]\n"
            f"Host: [yellow]{bind_host}[/yellow]\n"
            f"Port: [yellow]{bind_port}[/yellow]\n"
            f"Web UI (Frontend): {ui_label}\n"
            f"API Docs (Swagger): [bold green]http://{display_host}:{bind_port}/docs[/bold green]\n"
            f"Device: [cyan]{cfg.device}[/cyan]\n"
            f"Model: [cyan]{cfg.model_name}[/cyan]",
            title="Voice-Engine Server",
        )
    )

    log.info(
        "Launching Voice-Engine server on %s:%d (with_ui=%s, reload=%s)",
        bind_host,
        bind_port,
        with_ui,
        reload,
    )

    if reload:
        import os

        os.environ["UI_ENABLED"] = "true" if with_ui else "false"
        # In reload mode, uvicorn requires module path string
        uvicorn.run(
            "voice_engine.api.app:app",
            host=bind_host,
            port=bind_port,
            reload=True,
            access_log=False,
        )
    else:
        app_instance = create_app(config=cfg, with_ui=with_ui)
        uvicorn.run(
            app_instance,
            host=bind_host,
            port=bind_port,
            reload=False,
            access_log=False,
        )
