# Runpod Serverless Deployment Guide

This guide details the infrastructure setup on Runpod Serverless and backend integration for two core features: **Message Reading** and **Real-Time Voice Chat**.

---

## 1. Infrastructure Requirements & GPU Sizing

### 1.1. Recommended GPU Tiers
VoxCPM2 and AudioVAE require approximately 5GB of VRAM when loaded into memory.

| GPU Tier | Recommended Cards | Evaluation |
| :--- | :--- | :--- |
| **24GB VRAM (Optimal for Voice Chat)** | **RTX 3090, RTX 4090, A5000, L4** | RTF < 0.25x, ultra-fast chunk generation, smooth real-time conversational streaming. |
| **16GB VRAM (Cost-Effective)** | **RTX 4000 Ada, A4000** | RTF < 0.4x, suitable for message reading or moderate concurrency. |

> [!WARNING]
> **Hardware Exclusions:** Avoid Blackwell GPUs (RTX 5090) or legacy pre-Ampere cards (T4, V100, RTX 20xx) due to incompatibility or lack of bfloat16/CUDA 12.4 support.

---

## 2. Template & Endpoint Setup on Runpod Console

### 2.1. Template Configuration
1. Navigate to **Runpod Console** ➔ **Serverless** ➔ **Templates** ➔ **New Template**.
2. Configure template fields:
   * **Template Name:** `voice-cloning-worker`
   * **Container Image:** `<dockerhub-username>/voice-cloning-worker:<commit-sha>` hoặc `build-<run-number>` *(Cố định tag SHA hoặc build number khi deploy production để tránh worker sử dụng layer cache cũ của `:latest`)*.
   * **Container Registry Credentials:** Add Docker Hub username and Read-only Personal Access Token (if using a private repository).
   * **Container Disk:** `30 GB` (ensures sufficient disk space for the 12–15GB image and temporary audio cache).
   * **Environment Variables:**
     * `DEVICE=cuda`
     * `RECORD_SESSIONS=false`
     * `TQDM_DISABLE=1`
     * `HF_HUB_OFFLINE=1`
     * `MAX_TEXT_CHARS_STREAM=1500`
     * `MAX_TEXT_CHARS_BATCH=500`

### 2.2. Endpoint Configuration
1. Navigate to **Serverless** ➔ **Endpoints** ➔ **New Endpoint**.
2. Select the created template: `voice-cloning-worker`.
3. Configure operational settings:
   * **Active Workers (Min Workers):** Set to `1` *(Required for Voice Chat to eliminate cold-start latency and maintain hot VRAM Prompt Cache)*.
   * **Max Workers:** 3 – 5 (scale based on concurrent traffic).
   * **Idle Timeout:** 5 – 10 seconds.
   * **Execution Timeout:** `120` seconds.

---

## 3. Backend Integration (Python Client SDK / REST API)

### 3.1. Streaming Client Example (Voice Chat)

```python
import time
import requests

RUNPOD_API_KEY = "YOUR_RUNPOD_API_KEY"
ENDPOINT_ID = "YOUR_ENDPOINT_ID"
BASE_URL = f"https://api.runpod.ai/v2/{ENDPOINT_ID}"
HEADERS = {
    "Authorization": f"Bearer {RUNPOD_API_KEY}",
    "Content-Type": "application/json",
}


def stream_voice_chat(text: str, ref_audio_b64: str, prompt_text: str | None = None):
    payload = {
        "input": {
            "text": text,
            "ref_audio_base64": ref_audio_b64,
            "prompt_text": prompt_text,
            "stream": True,
            "language": "vi",
            "timesteps": 10,
        }
    }

    # 1. Submit job
    res = requests.post(f"{BASE_URL}/run", json=payload, headers=HEADERS).json()
    job_id = res["id"]

    # 2. Poll stream chunks
    while True:
        poll_res = requests.get(f"{BASE_URL}/stream/{job_id}", headers=HEADERS).json()
        status = poll_res.get("status")

        # Check for validation or execution failure
        if status == "FAILED":
            error_code = poll_res.get("error", "UNKNOWN_ERROR")
            raise RuntimeError(f"Runpod Job Failed: {error_code}")

        # Process received audio stream chunks
        stream_chunks = poll_res.get("stream", [])
        for entry in stream_chunks:
            # RunPod wraps worker yields in {"output": ...} envelope
            item = entry.get("output", entry)
            chunk_type = item.get("type")
            if chunk_type == "meta":
                print(f"Audio stream started: {item['sample_rate']}Hz, format: {item['format']}")
            elif chunk_type == "audio":
                pcm_base64 = item["chunk"]
                # Forward PCM chunk directly to WebRTC / WebSocket client
                handle_audio_chunk(pcm_base64)
            elif chunk_type == "done":
                print(f"Synthesis finished: {item['total_chunks']} chunks. Metrics: {item['metrics']}")
            elif chunk_type == "error":
                raise RuntimeError(f"Stream error: {item['error_code']} - {item['message']}")

        if status in ("COMPLETED", "CANCELLED", "TIMED_OUT"):
            break

        time.sleep(0.08)  # 80ms polling interval
```

### 3.2. Interruption Handling
When the user interrupts the bot, the backend must immediately terminate the Runpod job to free GPU compute:
```python
def cancel_generation(job_id: str):
    """Send immediate cancellation request when user interruption is detected."""
    requests.post(f"{BASE_URL}/cancel/{job_id}", headers=HEADERS)
```

### 3.3. Reference Audio Bandwidth Optimization
Instead of uploading an uncompressed WAV file (~1.3MB) on every conversation turn:
* Compress the character voice sample to **Opus (32kbps)** or **FLAC** once during character profile creation.
* The resulting Base64 payload shrinks to approximately **50KB** (Opus) or **600KB** (FLAC), significantly cutting network upload latency.
