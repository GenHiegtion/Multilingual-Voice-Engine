"""Deployment backends. Add a module per target and register it in make_backend."""

from __future__ import annotations

from eval.backends.base import AudioArrival, Backend, BackendError, SynthesisJob, SynthesisResult

__all__ = ["AudioArrival", "Backend", "BackendError", "SynthesisJob", "SynthesisResult", "make_backend"]


def make_backend(name: str, endpoint_id: str | None = None) -> Backend:
    """Create a backend by name, reading credentials from the environment."""
    if name == "runpod":
        from eval.backends.runpod import RunpodBackend

        return RunpodBackend.from_env(endpoint_id=endpoint_id)
    if name == "modal":
        from eval.backends.modal import ModalBackend

        return ModalBackend.from_env(endpoint_id=endpoint_id)
    raise BackendError(f"Unknown backend '{name}'. Available: runpod, modal")
