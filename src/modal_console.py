"""Modal deployment of the test console: a small CPU app that warms and watches the GPU app.

The page changes the GPU app's autoscaler at runtime (no redeploy) and shows its containers,
usage and cost. A warm-up always has an end time; ``enforce_timer`` runs every 5 minutes and
scales the GPU app back to zero once it passes.

Deploy (needs the ``voice-cloning-console`` secret, see docs/modal_deployment.md):
    uv run --extra modal modal deploy src/modal_console.py
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any

import modal
from grpclib import GRPCError
from modal._utils.async_utils import synchronizer
from modal.client import _Client
from modal_proto import api_pb2

APP_NAME = "voice-cloning-console"
GPU_APP_NAME = "voice-cloning"  # modal_app.APP_NAME
GPU_CLASS_NAME = "VoiceCloning"
SECRET_NAME = "voice-cloning-console"
STATE_DICT_NAME = "voice-cloning-console-state"

# Autoscaler values from src/modal_app.py; a deploy of the GPU app restores them
DEPLOY_DEFAULTS = MappingProxyType(
    {"min_containers": 0, "max_containers": 2, "scaledown_window": 30, "buffer_containers": 0}
)
# Approximate L40S price on Modal, for the warm-up estimate only; the cost panel shows billed amounts
DEFAULT_GPU_HOURLY_USD = 1.95
DEFAULT_USERNAME = "admin"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

TIMER_SCHEDULE = "*/5 * * * *"
STARTING_LOOKBACK = timedelta(minutes=10)  # Longer than a cold start (about 10 seconds)
# A /health call on a scaled-to-zero app waits for a full cold start
HEALTH_TIMEOUT_SECONDS = 180.0
FASTAPI_VERSION = "0.141.1"  # Same versions as uv.lock
HTTPX_VERSION = "0.28.1"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"fastapi=={FASTAPI_VERSION}", f"httpx=={HTTPX_VERSION}")
    .env({"TZ": "UTC"})
    # The page template is not a .py file, so the default filter would drop it
    .add_local_python_source("tts_console", ignore=["**/__pycache__/**"])
)

with image.imports():
    import httpx

    from tts_console import BackendError, Console, create_console_app

app = modal.App(APP_NAME, image=image)
log = logging.getLogger("modal_console")

_MODAL_ERRORS = (modal.exception.Error, GRPCError, ConnectionError, TimeoutError)


# The SDK has no public call to list or stop an app's containers; this does what
# `modal container list --app-id` and `modal container stop --graceful` do (Modal SDK 1.6)
@synchronizer.create_blocking
async def _stop_app_containers(app_id: str) -> int:
    client = await _Client.from_env()
    listing = await client._stub.TaskList(api_pb2.TaskListRequest(app_id=app_id))
    for task in listing.tasks:
        # Graceful: finish the current request; a hard stop would reschedule it on a new container
        await client._stub.ContainerStop(api_pb2.ContainerStopRequest(task_id=task.task_id, graceful=True))
    return len(listing.tasks)


def _percentiles(distributions: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            "unit": dist.unit,
            "percentiles": [{"percentile": p.percentile, "value": p.value} for p in dist.percentiles],
        }
        for name, dist in distributions.items()
    }


class ModalBackend:
    """``ScalingBackend`` for the deployed GPU app, through the Modal SDK."""

    def __init__(self, endpoint_url: str | None, proxy_key: str | None, proxy_secret: str | None) -> None:
        self._cls = modal.Cls.from_name(GPU_APP_NAME, GPU_CLASS_NAME)
        self._service_fn: modal.Function | None = None
        self._endpoint_url = endpoint_url.rstrip("/") if endpoint_url else None
        self._proxy = (proxy_key, proxy_secret) if proxy_key and proxy_secret else None

    def _service(self) -> modal.Function:
        if self._service_fn is None:
            self._cls.hydrate()
            # The class's container pool is one hidden Function; the SDK has no public accessor for its stats
            self._service_fn = self._cls._get_class_service_function()
        return self._service_fn

    def _call(self, what: str, func: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except _MODAL_ERRORS as err:
            log.warning("Modal call failed: %s on %s/%s", what, GPU_APP_NAME, GPU_CLASS_NAME, exc_info=True)
            raise BackendError(f"Could not {what}: {type(err).__name__}") from err

    def settings(self) -> dict[str, int | None]:
        """Current autoscaler settings of the GPU class."""
        return asdict(self._call("read autoscaler settings", lambda: self._service().autoscaler.settings()))

    def update(self, **changes: int) -> dict[str, int | None]:
        """Override autoscaler settings on the deployed GPU class."""
        log.info("Updating autoscaler of %s: %s", GPU_APP_NAME, changes)
        return asdict(self._call("update autoscaler", lambda: self._cls().update_autoscaler(**changes)))

    def live(self) -> dict[str, int]:
        """Container and input counts now; ``starting`` counts containers still loading."""

        def read() -> dict[str, int]:
            service = self._service()
            current = service.get_current_stats()
            recent = service.stats(since=datetime.now(UTC) - STARTING_LOOKBACK)
            return {
                "runners": current.num_total_runners,
                "starting": min(recent.container_creating_at_end_count, current.num_total_runners),
                "running_inputs": current.num_running_inputs,
                "backlog": current.backlog,
            }

        return self._call("read container state", read)

    def stats(self, seconds: int) -> dict[str, Any]:
        """Request and container figures over the last ``seconds``."""
        since = datetime.now(UTC) - timedelta(seconds=seconds)
        result = self._call("read usage stats", lambda: self._service().stats(since=since))
        return {
            "inputs": {
                "success": result.input_success_count,
                "failure": result.input_failure_count,
                "timeout": result.input_timeout_count,
                "running": result.input_running_at_end_count,
            },
            "containers": {
                "started": result.container_started_count,
                "errors": result.container_error_count,
                "creating": result.container_creating_at_end_count,
                "total": result.container_total_count,
            },
            "input_percentiles": _percentiles(result.input_percentile_stats),
            "container_percentiles": _percentiles(result.container_percentile_stats),
        }

    def costs(self, since: datetime, resolution: str) -> list[dict[str, Any]]:
        """Billed cost of the GPU app and this console since ``since``, per day or hour."""
        rows = self._call(
            "read the billing report",
            lambda: modal.Workspace.from_context().billing.report(start=since, resolution=resolution),
        )
        return [
            {
                "app": row.description,
                "start": row.interval_start.timestamp(),
                "cost": float(row.cost),
                "by_resource": {name: float(cost) for name, cost in row.cost_by_resource.items()},
            }
            for row in rows
            if row.description in (GPU_APP_NAME, APP_NAME)
        ]

    def stop_containers(self) -> int:
        """Stop every container of the GPU app after its current request; the app holds only the GPU class."""

        def stop() -> int:
            app_id = modal.App.lookup(GPU_APP_NAME).app_id
            if not app_id:
                raise BackendError(f"App {GPU_APP_NAME} is not deployed")
            return _stop_app_containers(app_id)

        stopped = self._call("stop the GPU containers", stop)
        log.info("Stopped %d container(s) of %s", stopped, GPU_APP_NAME)
        return stopped

    def health(self) -> dict[str, Any] | None:
        """``GET /health`` on the endpoint with the proxy token, or ``None`` when not configured."""
        if not (self._endpoint_url and self._proxy):
            return None
        headers = {"Modal-Key": self._proxy[0], "Modal-Secret": self._proxy[1]}
        started = time.monotonic()
        try:
            response = httpx.get(
                f"{self._endpoint_url}/health", headers=headers, timeout=HEALTH_TIMEOUT_SECONDS
            )
        except httpx.HTTPError as err:
            log.warning("Health check of %s failed", GPU_APP_NAME, exc_info=True)
            raise BackendError(f"Health check failed: {type(err).__name__}") from err
        if response.status_code != 200:
            raise BackendError(f"Health check returned HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as err:
            raise BackendError("Health check returned a body that is not JSON") from err
        if not isinstance(body, dict):
            raise BackendError("Health check returned an unexpected body")
        return {**body, "elapsed_seconds": time.monotonic() - started}


def _setup_logging() -> None:
    # voice_engine.core.logging would pull torch into this CPU image; same format, set once per container
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _gpu_hourly_usd() -> float:
    raw = os.environ.get("GPU_HOURLY_USD")
    if not raw:
        return DEFAULT_GPU_HOURLY_USD
    try:
        return float(raw)
    except ValueError:
        log.warning("GPU_HOURLY_USD is not a number; using %.2f", DEFAULT_GPU_HOURLY_USD)
        return DEFAULT_GPU_HOURLY_USD


def build_console() -> Console:
    """The console over the deployed GPU app, with state shared by the page and the timer."""
    backend = ModalBackend(
        os.environ.get("VOICE_CLONING_URL"),
        os.environ.get("MODAL_PROXY_TOKEN_ID"),
        os.environ.get("MODAL_PROXY_TOKEN_SECRET"),
    )
    state = modal.Dict.from_name(STATE_DICT_NAME, create_if_missing=True)
    return Console(backend, state, deploy_defaults=DEPLOY_DEFAULTS, gpu_hourly_usd=_gpu_hourly_usd())


_secret = modal.Secret.from_name(SECRET_NAME)


@app.function(secrets=[_secret], cpu=0.25, memory=512, scaledown_window=300, max_containers=1)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    """The console page and its API, behind the console password."""
    _setup_logging()
    return create_console_app(
        build_console(),
        os.environ.get("CONSOLE_USERNAME") or DEFAULT_USERNAME,
        os.environ.get("CONSOLE_PASSWORD"),
    )


@app.function(secrets=[_secret], cpu=0.125, memory=256, timeout=120, schedule=modal.Cron(TIMER_SCHEDULE))
def enforce_timer() -> None:
    """End an expired warm-up even when no one has the page open."""
    _setup_logging()
    build_console().reconcile()
