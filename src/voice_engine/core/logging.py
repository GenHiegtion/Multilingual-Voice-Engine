"""Centralized logging configuration for Voice-Engine."""

from __future__ import annotations

import logging
import sys

_LOGGING_INITIALIZED = False


class SafeStreamHandler(logging.StreamHandler):
    """StreamHandler that gracefully ignores I/O errors on closed streams during shutdown."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if self.stream and not getattr(self.stream, "closed", False):
                super().emit(record)
        except (ValueError, OSError):
            pass

    def handleError(self, record: logging.LogRecord) -> None:
        if self.stream and getattr(self.stream, "closed", False):
            return
        super().handleError(record)


def setup_logging(
    level: str | int = "INFO",
    log_format: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
) -> None:
    """Configure centralized logging format and log level for Voice-Engine.

    Args:
        level: Logging level (e.g. 'DEBUG', 'INFO', 'WARNING', 'ERROR').
        log_format: Log record formatting string.
    """
    global _LOGGING_INITIALIZED
    if _LOGGING_INITIALIZED:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level

    # Automatically silence tqdm progress bar spam when output is redirected to log files
    import os

    if not sys.stderr.isatty() and "TQDM_DISABLE" not in os.environ:
        os.environ["TQDM_DISABLE"] = "1"

    # Configure root logger with safe stream handler
    handler = SafeStreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S"))

    root_logger = logging.getLogger()
    # Avoid duplicate handlers if already configured by another runtime
    if not root_logger.handlers:
        root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)

    # Ensure voice_engine namespace logger inherits level
    voice_engine_logger = logging.getLogger("voice_engine")
    voice_engine_logger.setLevel(numeric_level)

    # Silence noisy third-party HTTP access and telemetry loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    _LOGGING_INITIALIZED = True
