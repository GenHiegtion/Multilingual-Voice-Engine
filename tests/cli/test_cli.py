"""Integration tests for Typer CLI commands."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from typer.testing import CliRunner

from voice_engine.cli.main import app
from voice_engine.core.exceptions import UnsupportedLanguageError

runner = CliRunner()

# Typer forces Rich colours when GITHUB_ACTIONS is set; escape codes can split an option name
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return ANSI_ESCAPE.sub("", text)


def test_cli_help():
    """Verify CLI help renders correctly."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Voice-Engine" in result.stdout
    assert "design" in result.stdout
    assert "clone" in result.stdout
    assert "batch" in result.stdout
    assert "download" in result.stdout
    assert "serve" in result.stdout
    assert "demo" in result.stdout
    assert "info" in result.stdout


def test_cli_info():
    """Verify voice-engine info command displays device and language table."""
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "Voice-Engine Configuration & Environment" in result.stdout
    assert "Language Codes" in result.stdout
    assert "Vietnamese" in result.stdout


def test_cli_download_help():
    """Verify voice-engine download command help."""
    result = runner.invoke(app, ["download", "--help"])
    assert result.exit_code == 0
    output = _plain(result.stdout)
    assert "model-id" in output
    assert "target-dir" in output


def test_cli_design_mocked(tmp_path: Path):
    """Verify voice-engine design synthesizes and saves audio output."""
    out_wav = tmp_path / "design_cli.wav"

    with patch("voice_engine.cli.main._get_engine") as mock_get_engine:
        mock_engine = MagicMock()
        mock_engine.synthesize.return_value = np.zeros(4800, dtype=np.float32)
        mock_engine.save_audio.return_value = out_wav
        mock_get_engine.return_value = mock_engine

        result = runner.invoke(
            app,
            [
                "design",
                "--text",
                "Hello world",
                "--control",
                "Warm female voice",
                "--lang",
                "vi",
                "-o",
                str(out_wav),
            ],
        )

        assert result.exit_code == 0
        assert "Audio successfully saved" in result.stdout
        mock_engine.synthesize.assert_called_once()


def test_cli_design_unsupported_language():
    """Verify voice-engine design with unsupported language returns error exit code."""
    with patch("voice_engine.cli.main._get_engine") as mock_get_engine:
        mock_engine = MagicMock()
        mock_engine.synthesize.side_effect = UnsupportedLanguageError("Unsupported language")
        mock_get_engine.return_value = mock_engine

        result = runner.invoke(app, ["design", "--text", "test", "--lang", "unknown_lang"])
        assert result.exit_code == 1
        assert "Error:" in result.stdout


def test_cli_clone_mocked(tmp_path: Path):
    """Verify voice-engine clone checks reference existence and runs synthesis."""
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(b"RIFF dummy wav data")
    out_wav = tmp_path / "cloned.wav"

    with patch("voice_engine.cli.main._get_engine") as mock_get_engine:
        mock_engine = MagicMock()
        mock_engine.synthesize.return_value = np.zeros(4800, dtype=np.float32)
        mock_engine.save_audio.return_value = out_wav
        mock_get_engine.return_value = mock_engine

        result = runner.invoke(
            app,
            [
                "clone",
                "--text",
                "Testing cloning",
                "--ref",
                str(ref_wav),
                "-o",
                str(out_wav),
            ],
        )

        assert result.exit_code == 0
        assert "Cloned audio successfully saved" in result.stdout


def test_cli_serve_delegates():
    """Verify voice-engine serve invokes api.server.run_server."""
    with patch("voice_engine.api.server.run_server") as mock_run_server:
        result = runner.invoke(app, ["serve", "--port", "9000", "--no-ui"])
        assert result.exit_code == 0
        mock_run_server.assert_called_once_with(
            host=None,
            port=9000,
            reload=False,
            with_ui=False,
        )


def test_cli_demo_delegates():
    """Verify voice-engine demo invokes ui.app.run_ui."""
    with patch("voice_engine.ui.app.run_ui") as mock_run_ui:
        result = runner.invoke(app, ["demo", "--port", "7890"])
        assert result.exit_code == 0
        mock_run_ui.assert_called_once_with(
            host=None,
            port=7890,
            share=False,
        )
