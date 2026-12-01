"""Test console for the Modal deployment: warm the GPU app on demand and watch its state.

``console`` holds the logic, ``web`` the FastAPI app and page. Neither imports Modal, so both
run and are tested anywhere; ``modal_console`` connects them to the deployed app.
"""

from tts_console.console import BackendError, Console, ConsoleError, ScalingBackend
from tts_console.web import create_console_app

__all__ = ["BackendError", "Console", "ConsoleError", "ScalingBackend", "create_console_app"]
