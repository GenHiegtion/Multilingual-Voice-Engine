"""Experiment: VoxCPM2 on audio.cpp (C++/ggml) instead of PyTorch, to measure the cold start.

A separate Modal app: deploying, testing or stopping it does not touch ``voice-cloning``. GPU, CPU,
memory and scaling match ``modal_app.py`` so the two can be compared. See docs/audiocpp_experiment.md.

Deploy:  uv run --extra modal modal deploy src/modal_audiocpp.py
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request

import modal

APP_NAME = "voice-cloning-audiocpp-test"
GPU = "L40S"
CPU_CORES = 4.0
MEMORY_MIB = 16 * 1024
REQUEST_TIMEOUT_SECONDS = 10 * 60
STARTUP_TIMEOUT_SECONDS = 5 * 60
SCALEDOWN_WINDOW_SECONDS = 30
MAX_CONTAINERS = 1  # Cost guard: one GPU at most for this test

# Official CUDA 12.9 image, build full-cuda12-20261216-95598c8 (audio.cpp commit 95598c8)
AUDIOCPP_IMAGE = (
    "ghcr.io/0xshug0/audio.cpp@sha256:574289840e89c3c22856abe2da7201a23b8053b057c322065fc9b7567cfbe3ce"
)
AUDIOCPP_DIR = "/app"

GGUF_REPO = "audio-cpp/audio.cpp-gguf"
GGUF_REVISION = "6cfb9fb92f11caa4c99665eff95f9ed44daad818"
GGUF_FILE = "VoxCPM2-GGUF/voxcpm2-orig.gguf"  # Original dtypes, not quantized
MODEL_DIR = "/models"

SERVER_PORT = 8080
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"
SERVER_CONFIG_PATH = "/tmp/audiocpp_server.json"
SERVER_CONFIG = {
    "host": "127.0.0.1",
    "port": SERVER_PORT,
    "backend": "cuda",
    "device": 0,
    "threads": int(CPU_CORES),
    "lazy_load": False,  # /health answers only once the model is on the GPU
    "models": [
        {
            "id": "voxcpm2",
            "family": "voxcpm2",
            "path": f"{MODEL_DIR}/{GGUF_FILE}",
            "task": "tts",
            "mode": "streaming",
            "session_options": {
                "voxcpm2.mem_saver": "false",  # Keep the compute graphs between requests
                "voxcpm2.prompt_cache_slots": "16",
            },
        }
    ],
}


def download_weights() -> None:
    """Image build step: store the pinned GGUF in the image."""
    from huggingface_hub import hf_hub_download

    hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION, local_dir=MODEL_DIR)


image = (
    modal.Image.from_registry(
        AUDIOCPP_IMAGE,
        add_python="3.12",
        # The published image runs as "ubuntu" behind an entrypoint that only knows audio.cpp commands
        setup_dockerfile_commands=["USER root", "ENTRYPOINT []"],
    )
    .uv_pip_install("fastapi==0.115.*", "httpx==0.28.*", "huggingface-hub>=0.30,<2")
    .run_function(download_weights)
    .add_local_python_source("audiocpp_web")
)

with image.imports():
    from audiocpp_web import create_web_app

app = modal.App(APP_NAME, image=image)


def start_server() -> subprocess.Popen:
    """Start audiocpp_server and return once it has loaded the model."""
    with open(SERVER_CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(SERVER_CONFIG, file)
    library_path = f"{AUDIOCPP_DIR}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    process = subprocess.Popen(
        [f"{AUDIOCPP_DIR}/audiocpp_server", "--config", SERVER_CONFIG_PATH, "--no-ui"],
        cwd=AUDIOCPP_DIR,
        env={**os.environ, "LD_LIBRARY_PATH": library_path},
    )
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"audiocpp_server exited with code {process.returncode} while starting")
        try:
            with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=2):
                return process
        except (urllib.error.URLError, OSError):
            time.sleep(0.1)


def gpu_name() -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or "unknown"


@app.cls(
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    timeout=REQUEST_TIMEOUT_SECONDS,
    startup_timeout=STARTUP_TIMEOUT_SECONDS,
    scaledown_window=SCALEDOWN_WINDOW_SECONDS,
    min_containers=0,
    max_containers=MAX_CONTAINERS,
)
@modal.concurrent(max_inputs=1)
class VoiceCloningAudioCpp:
    @modal.enter()
    def load(self) -> None:
        start = time.perf_counter()
        self.server = start_server()
        load_seconds = round(time.perf_counter() - start, 2)
        self.runtime = {
            "engine": "audio.cpp",
            "gpu_name": gpu_name(),
            "weights": GGUF_FILE,
            "model_load_seconds": load_seconds,
        }
        print(f"audiocpp_server ready in {load_seconds}s")

    @modal.exit()
    def stop(self) -> None:
        self.server.terminate()

    @modal.asgi_app(requires_proxy_auth=True)
    def web(self):
        return create_web_app(SERVER_URL, self.runtime)
