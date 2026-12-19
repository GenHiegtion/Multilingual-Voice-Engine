"""Modal deployment: the Voice Cloning service as an authenticated HTTP endpoint on an L40S.

The model runs on audio.cpp (C++/ggml, ``ENGINE_BACKEND=audiocpp``) instead of PyTorch: same VoxCPM2
weights as a GGUF, same block chunking, anchor chaining and prompt cache, without torch.compile, so a
cold start takes about 8 s instead of about 80 s, and synthesis runs about 2.5x faster.

The image bakes in the weights and the compiled extension, so a container only loads them from local
disk. Containers scale to zero after ``SCALEDOWN_WINDOW_SECONDS`` without requests; the next request
waits for a cold start (image pull, model load and warm-up).

Deploy (needs ``modal setup`` once):  uv run --extra modal modal deploy src/modal_app.py
HTTP API: see ``modal_web`` and docs/modal_deployment.md.
"""

from __future__ import annotations

import logging
import os

import modal

APP_NAME = "voice-cloning"
GPU = "L40S"
REGION = "us"  # Next to the orchestrator and LLM in Virginia; Modal adds a regional surcharge
CPU_CORES = 4.0
MEMORY_MIB = 16 * 1024
REQUEST_TIMEOUT_SECONDS = 10 * 60
STARTUP_TIMEOUT_SECONDS = 5 * 60  # Model load and warm-up on a cold start
SCALEDOWN_WINDOW_SECONDS = 30  # Idle time is billed; a request after this waits for a cold start
MIN_CONTAINERS = 0
MAX_CONTAINERS = 2  # Cost guard while testing

# audio.cpp commit 95598c8: the runtime compiled into the voxcpm_audiocpp extension (native/)
AUDIOCPP_REPO = "https://github.com/0xShug0/audio.cpp"
AUDIOCPP_COMMIT = "95598c89c80d8de3f455f2270d62a48317670d66"
AUDIOCPP_SOURCE_DIR = "/build/audiocpp"
# Same toolchain and CUDA options as audio.cpp's official CUDA image (.devops/cuda.Dockerfile at that
# commit), compiled only for the L40S (sm_89)
CUDA_DEVEL_IMAGE = "nvidia/cuda:12.9.2-devel-ubuntu24.04"
GCC_VERSION = "14"
EXTENSION_CMAKE_ARGS = (
    "-DENGINE_ENABLE_CUDA=ON -DENGINE_ENABLE_CUDA_GRAPHS=ON -DENGINE_ENABLE_OPENMP=ON "
    "-DENGINE_ENABLE_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=89-real"
)

GGUF_REPO = "audio-cpp/audio.cpp-gguf"
GGUF_REVISION = "6cfb9fb92f11caa4c99665eff95f9ed44daad818"
GGUF_FILE = "VoxCPM2-GGUF/voxcpm2-orig.gguf"  # Original dtypes, not quantized
MODEL_DIR = "/models"

# voice_engine's runtime dependencies from pyproject.toml, without PyTorch and VoxCPM: keep in step
ENGINE_PACKAGES = (
    "soundfile>=0.13",
    "numpy>=1.26",
    "pydantic>=2.0",
    "pydantic-settings>=2.0",
    "typer>=0.12",
    "rich>=13.0",
    "fastapi>=0.115",
    "uvicorn[standard]>=0.30",
    "python-multipart>=0.0.9",
    "httpx>=0.27",
    "librosa>=0.10.0",
    "soxr>=0.3.7",
    "huggingface-hub>=0.20.0",
)


def download_weights() -> None:
    """Image build step: store the pinned GGUF in the image."""
    from huggingface_hub import hf_hub_download

    hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION, local_dir=MODEL_DIR)


image = (
    modal.Image.from_registry(CUDA_DEVEL_IMAGE, add_python="3.12")
    # Build tools for the extension; ffmpeg normalizes reference clips
    .apt_install(
        "git",
        "cmake",
        "ninja-build",
        f"gcc-{GCC_VERSION}",
        f"g++-{GCC_VERSION}",
        "libgomp1",
        "ffmpeg",
        "libsndfile1",
    )
    .run_commands(
        f"git clone {AUDIOCPP_REPO} {AUDIOCPP_SOURCE_DIR}",
        f"git -C {AUDIOCPP_SOURCE_DIR} checkout {AUDIOCPP_COMMIT}",
        f"git -C {AUDIOCPP_SOURCE_DIR} submodule update --init --recursive",
    )
    .uv_pip_install(*ENGINE_PACKAGES)
    .run_function(download_weights)
    .add_local_dir("native", remote_path="/build/native", copy=True)
    .run_commands(
        f"CC=gcc-{GCC_VERSION} CXX=g++-{GCC_VERSION} CUDAHOSTCXX=g++-{GCC_VERSION} "
        f"AUDIOCPP_SOURCE_DIR={AUDIOCPP_SOURCE_DIR} CMAKE_ARGS='{EXTENSION_CMAKE_ARGS}' "
        "python -m pip install /build/native"
    )
    .env(
        {
            "ENGINE_BACKEND": "audiocpp",
            "AUDIOCPP_MODEL_PATH": f"{MODEL_DIR}/{GGUF_FILE}",
            "AUDIOCPP_THREADS": str(int(CPU_CORES)),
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
    region=REGION,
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
        log.info("Engine ready: %s", self.engine.runtime_info)

    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        return create_web_app(self.service, self.engine.runtime_info)
