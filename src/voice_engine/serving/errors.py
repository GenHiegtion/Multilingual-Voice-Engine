"""Service error type carrying a stable error code for clients."""

from __future__ import annotations


class ServingError(Exception):
    """A request failed for a reason the client can act on, identified by ``code``.

    Codes are part of the service contract: INVALID_PARAM, TEXT_TOO_LONG,
    TEXT_TOO_LONG_FOR_BATCH, REF_AUDIO_TOO_LARGE, REF_AUDIO_INVALID_BASE64,
    REF_AUDIO_UNREADABLE, REF_AUDIO_TOO_SHORT, REF_AUDIO_TOO_LONG, CUDA_OOM, INFERENCE_ERROR.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
