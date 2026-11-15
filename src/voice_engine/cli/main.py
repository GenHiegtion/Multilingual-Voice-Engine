"""Command Line Interface for Voice-Engine powered by Typer and Rich."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from voice_engine.core.config import (
    SUPPORTED_LANGUAGES,
    Settings,
    get_settings,
    resolve_model_path,
)
from voice_engine.core.device import resolve_device, resolve_optimize
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.logging import setup_logging

app = typer.Typer(
    name="voice-engine",
    help="Voice-Engine: Multilingual Text-to-Speech system powered by VoxCPM2",
    add_completion=False,
)
console = Console()

LANG_HELP = (
    "Text segmentation hint ('auto' or en, vi, zh, fr, es, pt, hi, ar). "
    "Selects sentence-splitting rules only; the model detects the language from the text"
)


def _get_engine(config: Settings | None = None) -> VoiceEngine:
    """Instantiate and load the engine with user status display."""
    setup_logging()
    cfg = config or get_settings()
    console.print(
        f"[bold cyan]Initializing Voice-Engine[/bold cyan] (device: [yellow]{cfg.device}[/yellow], "
        f"model: [yellow]{cfg.model_name}[/yellow])..."
    )
    return VoiceEngine.from_config(cfg)


@app.command(name="design")
def design(
    text: Annotated[str, typer.Option("--text", "-t", help="Text to synthesize")],
    control: Annotated[
        str | None,
        typer.Option("--control", "-c", "--voice-description", help="Natural language voice description"),
    ] = None,
    lang: Annotated[
        str,
        typer.Option("--lang", "-l", help=LANG_HELP),
    ] = "auto",
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output audio file path (.wav)"),
    ] = Path("output.wav"),
    cfg_value: Annotated[float, typer.Option("--cfg", help="Classifier-Free Guidance strength")] = 2.0,
    timesteps: Annotated[int, typer.Option("--timesteps", help="Diffusion timesteps")] = 10,
    seed: Annotated[
        int | None, typer.Option("--seed", help="Random seed for deterministic generation")
    ] = None,
) -> None:
    """Synthesize speech using Voice Design (natural language voice description)."""
    try:
        engine = _get_engine()
        with console.status("[bold green]Synthesizing audio with Voice Design..."):
            audio = engine.synthesize(
                text=text,
                language=lang,
                voice_description=control,
                cfg_value=cfg_value,
                timesteps=timesteps,
                seed=seed,
            )
            saved_path = engine.save_audio(audio, output)
        console.print(f"✨ Audio successfully saved to: [bold green]{saved_path}[/bold green]")
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command(name="clone")
def clone(
    text: Annotated[str, typer.Option("--text", "-t", help="Text to synthesize")],
    ref: Annotated[
        Path,
        typer.Option("--ref", "-r", "--prompt-wav", help="Path to reference audio file (.wav)"),
    ],
    prompt_text: Annotated[
        str | None,
        typer.Option(
            "--prompt-text",
            "-p",
            help="Exact transcript of the reference audio for Ultimate Cloning",
        ),
    ] = None,
    control: Annotated[
        str | None,
        typer.Option("--control", "-c", help="Optional voice style or emotion guidance"),
    ] = None,
    lang: Annotated[
        str,
        typer.Option("--lang", "-l", help=LANG_HELP),
    ] = "auto",
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output audio file path (.wav)"),
    ] = Path("clone_output.wav"),
    cfg_value: Annotated[float, typer.Option("--cfg", help="Classifier-Free Guidance strength")] = 2.0,
    timesteps: Annotated[int, typer.Option("--timesteps", help="Diffusion timesteps")] = 10,
    seed: Annotated[
        int | None, typer.Option("--seed", help="Random seed for deterministic generation")
    ] = None,
) -> None:
    """Synthesize speech using Voice Cloning (or Ultimate Cloning when --prompt-text is provided)."""
    if not ref.exists():
        console.print(f"[bold red]Error:[/bold red] Reference file not found: {ref}")
        raise typer.Exit(code=1)

    try:
        engine = _get_engine()
        with console.status("[bold green]Cloning voice and synthesizing audio..."):
            audio = engine.synthesize(
                text=text,
                language=lang,
                voice_description=control,
                reference_wav=ref,
                prompt_text=prompt_text,
                cfg_value=cfg_value,
                timesteps=timesteps,
                seed=seed,
            )
            saved_path = engine.save_audio(audio, output)
        console.print(f"✨ Cloned audio successfully saved to: [bold green]{saved_path}[/bold green]")
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command(name="batch")
def batch(
    input_file: Annotated[
        Path,
        typer.Option("--input", "-i", help="Text file containing sentences to synthesize (one per line)"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory where generated audio files will be stored"),
    ] = Path("./batch_out"),
    control: Annotated[str | None, typer.Option("--control", "-c", help="Optional voice description")] = None,
    ref: Annotated[
        Path | None,
        typer.Option("--ref", "-r", help="Optional reference audio for cloning"),
    ] = None,
    lang: Annotated[str, typer.Option("--lang", "-l", help=LANG_HELP)] = "auto",
    cfg_value: Annotated[float, typer.Option("--cfg", help="Classifier-Free Guidance strength")] = 2.0,
    timesteps: Annotated[int, typer.Option("--timesteps", help="Diffusion timesteps")] = 10,
    seed: Annotated[
        int | None, typer.Option("--seed", help="Random seed for deterministic generation")
    ] = None,
    speed: Annotated[float, typer.Option("--speed", "-s", help="Speech rate speed modifier")] = 1.0,
) -> None:
    """Batch synthesize multiple texts from an input file."""
    if not input_file.exists():
        console.print(f"[bold red]Error:[/bold red] Input file not found: {input_file}")
        raise typer.Exit(code=1)

    lines = [line.strip() for line in input_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        console.print("[yellow]Input file contains no valid text lines.[/yellow]")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    engine = _get_engine()

    console.print(f"Processing [bold cyan]{len(lines)}[/bold cyan] lines...")
    for idx, line in enumerate(lines, start=1):
        out_file = output_dir / f"output_{idx:04d}.wav"
        console.print(f"[{idx}/{len(lines)}] Synthesizing: '{line[:40]}...'")
        audio = engine.synthesize(
            text=line,
            language=lang,
            voice_description=control,
            reference_wav=ref,
            cfg_value=cfg_value,
            timesteps=timesteps,
            seed=seed,
            speed=speed,
        )
        engine.save_audio(audio, out_file)

    console.print(f"🎉 Batch synthesis complete. Audio files saved to: [bold green]{output_dir}[/bold green]")


@app.command(name="download")
def download(
    model_id: Annotated[
        str,
        typer.Option("--model-id", "-m", help="HuggingFace repository ID to download"),
    ] = "openbmb/VoxCPM2",
    target_dir: Annotated[
        Path,
        typer.Option("--target-dir", "-d", help="Local directory to store model weights"),
    ] = Path("models/voxcpm"),
) -> None:
    """Download VoxCPM2 model weights directly into the local models/ directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as err:
        console.print(
            "[bold red]huggingface_hub is required.[/bold red] Run `uv sync` to install dependencies."
        )
        raise typer.Exit(code=1) from err

    console.print(
        Panel.fit(
            f"[bold cyan]Downloading Model Checkpoint[/bold cyan]\n"
            f"Source Repository: [yellow]{model_id}[/yellow]\n"
            f"Target Directory:  [green]{target_dir}[/green]",
            title="Model Downloader",
        )
    )

    target_dir.mkdir(parents=True, exist_ok=True)
    with console.status(f"[bold green]Downloading weights for {model_id} to {target_dir}..."):
        snapshot_download(
            repo_id=model_id,
            local_dir=str(target_dir),
            local_dir_use_symlinks=False,
        )

    console.print(f"✅ Model successfully downloaded to [bold green]{target_dir}[/bold green]!")
    console.print("Voice-Engine will now automatically load weights from this local folder.")


@app.command(name="serve")
def serve(
    host: Annotated[str | None, typer.Option("--host", "-h", help="Host address to bind")] = None,
    port: Annotated[int | None, typer.Option("--port", "-p", help="Port number to bind")] = None,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload for development")] = False,
    ui: Annotated[bool, typer.Option("--ui/--no-ui", help="Mount Web UI on root (default: enabled)")] = True,
) -> None:
    """Start the Voice-Engine server (FastAPI REST API + Gradio Web UI on single port)."""
    from voice_engine.api.server import run_server

    run_server(host=host, port=port, reload=reload, with_ui=ui)


@app.command(name="demo")
def demo(
    host: Annotated[str | None, typer.Option("--host", "-h", help="Host address for UI")] = None,
    port: Annotated[int | None, typer.Option("--port", "-p", help="Port number for UI")] = None,
    share: Annotated[bool, typer.Option("--share", help="Create a public Gradio shareable link")] = False,
) -> None:
    """Launch the standalone interactive Web UI (Gradio Studio)."""
    from voice_engine.ui.app import run_ui

    run_ui(host=host, port=port, share=share)


@app.command(name="info")
def info() -> None:
    """Display environment diagnostics, device resolution, and supported languages."""
    settings = get_settings()
    resolved_dev = resolve_device(settings.device)
    optimize_safe = resolve_optimize(resolved_dev)
    resolved_model = resolve_model_path(settings.model_name)
    is_local_model = Path(resolved_model).exists()

    table = Table(
        title="Voice-Engine Configuration & Environment",
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column("Property", style="dim", width=26)
    table.add_column("Value", style="bold")

    table.add_row("Configured Model", settings.model_name)
    model_status = "[green](Local)[/green]" if is_local_model else "[yellow](HuggingFace Hub)[/yellow]"
    table.add_row("Resolved Model Path", f"{resolved_model} {model_status}")
    table.add_row("Configured Device", settings.device)
    table.add_row("Resolved Device", resolved_dev)
    table.add_row("Optimize (torch.compile)", f"{optimize_safe} (device: {resolved_dev})")
    table.add_row("PyTorch Version", torch.__version__)
    table.add_row("Apple Silicon MPS Available", str(torch.backends.mps.is_available()))
    table.add_row("NVIDIA CUDA Available", str(torch.cuda.is_available()))
    table.add_row("Max Audio Seconds", str(settings.max_audio_seconds))
    table.add_row("Request Timeout", f"{settings.request_timeout}s")

    console.print(table)

    lang_table = Table(
        title="Language Codes (sentence-splitting rules)", show_header=True, header_style="bold cyan"
    )
    lang_table.add_column("Code", style="green", width=10)
    lang_table.add_column("Rules", style="white")

    lang_table.add_row("auto", "All rules combined (any language)")
    for code, name in SUPPORTED_LANGUAGES.items():
        lang_table.add_row(code, name)

    console.print(lang_table)
    console.print(
        "[dim]The model detects the language from the text and supports 30 languages; "
        "--lang only selects how text is split into sentences.[/dim]"
    )


if __name__ == "__main__":
    app()
