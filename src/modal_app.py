"""Modal deployment: the Voice Cloning service as an authenticated HTTP endpoint on an L40S.

The image bakes in the model weights, so a container only loads them from local disk. Containers
scale to zero after ``SCALEDOWN_WINDOW_SECONDS`` without requests; the next request waits for a
cold start (image pull, model load, compile and warm-up).

Deploy (needs ``modal setup`` once):  uv run --extra modal modal deploy src/modal_app.py
HTTP API: see ``modal_web`` and docs/modal_deployment.md.
"""

from __future__ import annotations

import logging
import os

import modal

APP_NAME = "voice-cloning"
GPU = "L40S"
CPU_CORES = 4.0
MEMORY_MIB = 16 * 1024
REQUEST_TIMEOUT_SECONDS = 10 * 60
STARTUP_TIMEOUT_SECONDS = 15 * 60  # Model load, torch.compile and warm-up on a cold start
SCALEDOWN_WINDOW_SECONDS = 30  # Idle time is billed; a request after this waits for a cold start
MIN_CONTAINERS = 0
MAX_CONTAINERS = 2  # Cost guard while testing

UV_VERSION = "0.12.1"
MODEL_REPO = "openbmb/VoxCPM2"
VOXCPM_REVISION = "32279effe8c19989596f05d353d1447f51d9e915"  # Same pin as the RunPod image
MODEL_DIR = "/models/voxcpm"


def download_weights() -> None:
    """Image build step: store the pinned VoxCPM2 checkpoint in the image."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_REPO, revision=VOXCPM_REVISION, local_dir=MODEL_DIR)


image = (
    modal.Image.debian_slim(python_version="3.12")
    # ffmpeg normalizes reference clips; gcc lets Triton build kernels for torch.compile
    .apt_install("ffmpeg", "libsndfile1", "gcc", "libc6-dev")
    .uv_sync(uv_version=UV_VERSION)
    .run_function(download_weights)
    .env(
        {
            "MODEL_NAME": MODEL_DIR,
            "AUTO_DOWNLOAD": "false",
            "DEVICE": "cuda",
            "RECORD_SESSIONS": "false",
            "TQDM_DISABLE": "1",
            "HF_HUB_OFFLINE": "1",
        }
    )
    .add_local_python_source("voice_engine", "modal_web")
)

with image.imports():
    from modal_web import create_web_app
    from voice_engine.core.engine import VoiceEngine
    from voice_engine.core.logging import setup_logging
    from voice_engine.serving import CloneService

app = modal.App(APP_NAME, image=image)
log = logging.getLogger("modal_app")


def replace_container() -> None:
    """Exit so Modal starts a fresh container (the GPU did not recover from an OOM)."""
    os._exit(1)


@app.cls(
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    timeout=REQUEST_TIMEOUT_SECONDS,
    startup_timeout=STARTUP_TIMEOUT_SECONDS,
    scaledown_window=SCALEDOWN_WINDOW_SECONDS,
    min_containers=MIN_CONTAINERS,
    max_containers=MAX_CONTAINERS,
)
@modal.concurrent(max_inputs=1)  # One synthesis per GPU; further requests go to another container
class VoiceCloning:
    @modal.enter()
    def load(self) -> None:
        """Load the model and warm it up. Any failure fails the container start."""
        setup_logging()
        log.info("Loading VoiceEngine for Modal...")
        self.engine = VoiceEngine.from_config()
        self.engine.load_model()
        self.engine.warmup()
        self.service = CloneService.from_settings(self.engine, on_unhealthy=replace_container)
        log.info("Engine ready")

    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        return create_web_app(self.service, self.engine.runtime_info)
