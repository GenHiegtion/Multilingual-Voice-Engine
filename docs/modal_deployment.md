# Modal Deployment Guide

The Modal deployment serves **Voice Cloning only**, with the same request fields, messages and
error codes as the RunPod worker. Every request carries a reference clip and the text to read
in that voice.

---

## 1. How the Deployment Is Built

| Piece | Where | Role |
|---|---|---|
| `voice_engine.serving` | `main` branch, shared by every deployment | Request validation, reference clip normalization and cache, streaming, CUDA OOM recovery |
| `src/modal_web.py` | this branch only | FastAPI app: `POST /clone` (NDJSON stream or JSON) and `GET /health` |
| `src/modal_app.py` | this branch only | Modal image, GPU and scaling settings, model load and warm-up per container |

Changes to request handling go to `main` and reach this branch by merging `main`, then
redeploying.

### 1.1. Image

Modal builds the image itself; there is no Docker Hub step.

1. `debian_slim` with Python 3.12, plus `ffmpeg`, `libsndfile1`, `gcc` and `libc6-dev`
   (ffmpeg normalizes reference clips; gcc lets Triton build kernels for `torch.compile`).
2. `uv sync --frozen` from `pyproject.toml` and `uv.lock` (uv 0.12.1), so torch and VoxCPM
   match the lockfile exactly.
3. The VoxCPM2 checkpoint at the pinned revision (the same pin as the RunPod image) is
   downloaded into `/models/voxcpm`.
4. The `voice_engine` package and `modal_web.py` are added last, so a code change rebuilds
   only that layer.

Runtime environment: `MODEL_NAME=/models/voxcpm`, `AUTO_DOWNLOAD=false`, `DEVICE=cuda`,
`RECORD_SESSIONS=false`, `TQDM_DISABLE=1`, `HF_HUB_OFFLINE=1`.

### 1.2. Resources and Scaling

All settings are constants at the top of `src/modal_app.py`.

| Setting | Value | Why |
|---|---|---|
| GPU | `L40S` (48 GB, Ada) | Same architecture as the RTX 4090 used on RunPod, enough memory bandwidth for real-time streaming |
| CPU / memory | 4 cores / 16 GiB | Model load, ffmpeg and Triton compilation |
| Inputs per container | 1 | One synthesis per GPU; a second concurrent request starts another container |
| `min_containers` | 0 | Scale to zero while testing: no cost without traffic |
| `scaledown_window` | 30 s | A container stays warm 30 s after its last request. Idle time is billed like busy time, but a request after the window waits for a cold start (about 100 s, also billed) |
| `max_containers` | 2 | Cost guard while testing |
| `timeout` | 600 s | Per request |
| `startup_timeout` | 900 s | Cold start: model load, `torch.compile` and warm-up |

A container that fails to load the model or whose warm-up fails (`WarmupError`) fails its
start, and Modal does not route requests to it.

---

## 2. First-Time Setup

```bash
uv sync --extra dev --extra modal   # test tools and the Modal CLI in the project environment
uv run --extra modal modal setup        # opens the browser to authenticate
uv run --extra modal modal workspace proxy-tokens create   # prints a token ID (wk-...) and secret (ws-...)
```

Keep the proxy token secret: it is the only thing protecting the endpoint. Store it in the
client's secret store, never in this repository.

## 3. Deploy

Run from the repository root (the image build reads `pyproject.toml` and `uv.lock` from the
current directory):

```bash
uv run --extra modal modal deploy src/modal_app.py
```

The command prints the endpoint URL, of the form
`https://<workspace>--voice-cloning-voicecloning-web.modal.run`. The first deploy builds the
image (several minutes, mostly the dependency and weights layers); later deploys reuse cached
layers.

Logs: `uv run --extra modal modal app logs voice-cloning`, or the Modal dashboard.

### Automatic Deploy (GitHub Actions)

`.github/workflows/deploy-modal.yml` lints, tests and deploys on every push to `deploy/modal` that
changes `src/**`, `pyproject.toml` or `uv.lock`; pushes that touch only docs, eval or tests do not
deploy. "Run workflow" on the Actions tab redeploys without a new commit.

The workflow needs two repository secrets, `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`: a Modal
**API token** (dashboard → Settings → API Tokens, or `modal token new`). The proxy token from
section 2 only calls the endpoint and cannot deploy.

### Changing Autoscaling Without a Deploy

`min_containers`, `max_containers`, `scaledown_window` and `buffer_containers` can be changed on
the running app, effective in seconds:

```bash
uv run --extra modal python -c "import modal; modal.Cls.from_name('voice-cloning', 'VoiceCloning')().update_autoscaler(min_containers=1)"
```

The override lasts until the next deploy, which restores the values in `src/modal_app.py`.
Settings read from the environment (`.env(...)` in the image, defaults in `config.py`) need a
deploy.

---

### 3.1. What Persists and What a New Terminal Needs

Persists across terminals and reboots, nothing to redo:

* **Modal login:** `modal setup` stores the account token in `~/.modal.toml`.
* **Modal CLI:** installed in the project `.venv` by `uv sync --extra dev --extra modal`. uv keeps
  only the extras named in the last `uv sync` or `uv run`, so `uv run --extra modal ...` drops the
  test tools (ruff, pytest) and a plain `uv run` drops the Modal CLI; the next command that names
  the extra reinstalls it in a second.
* **The deployed app and its URL:** the app keeps running (scaled to zero) until
  `modal app stop voice-cloning`, and redeploys keep the same URL.
* **Image layers:** later deploys rebuild only the layers whose inputs changed.

Lives only in one terminal, set again in every new one:

```bash
cd ~/Documents/Multilingual-TTS
```

```bash
read -s "TOKEN?Proxy token (wk-....ws-...): "; echo
```

```bash
URL="https://YOUR-WORKSPACE--voice-cloning-voicecloning-web.modal.run"
```

```bash
curl -s -H "Authorization: Bearer $TOKEN" "$URL/health"; echo
```

The proxy token secret is shown only once when created. If it is lost, create a new token and
delete the old one with `modal workspace proxy-tokens delete`.

## 4. HTTP API

Every request needs the proxy token, either as `Modal-Key` / `Modal-Secret` headers or as
`Authorization: Bearer <token-id>.<token-secret>`. Requests without it get `401`.

### 4.1. `GET /health`

```json
{"status": "ok", "runtime": {"device": "cuda", "gpu_name": "NVIDIA L40S", "nvidia_driver": "...", "torch": "...", "compile_active": true}}
```

On a scaled-to-zero app this request starts a container, so it also works as a warm-up call.

### 4.2. `POST /clone`

The body is the same object as the RunPod job `input`:

| Field | Type | Default | Notes |
|---|---|---|---|
| `text` | string | required | Up to 1500 characters (stream) or 500 (whole file) |
| `ref_audio_base64` | string | required | Any format ffmpeg reads, 1–30 s, at most 6 MB of Base64 |
| `prompt_text` | string | none | Transcript of the reference clip |
| `stream` | bool | `true` | `false` returns one Base64 WAV |
| `language` | string | `"auto"` | `auto`, `vi`, `en`, `zh`, `fr`, `es`, `pt`, `hi`, `ar` |
| `timesteps` | int | `10` | Diffusion steps |
| `cfg_value` | float | `2.0` | Guidance strength |
| `seed` | int | none | Reproducible output |
| `speed` | float | `1.0` | Whole file only |

Unknown fields are rejected with `INVALID_PARAM`.

**Streaming response** (`200`, `Content-Type: application/x-ndjson`): one JSON message per line.

```
{"type":"meta","sample_rate":48000,"channels":1,"format":"pcm_s16le"}
{"type":"audio","index":0,"chunk":"<Base64 PCM16>"}
{"type":"audio","index":1,"chunk":"<Base64 PCM16>"}
{"type":"done","total_chunks":2,"metrics":{"...":"...","runtime":{"gpu_name":"NVIDIA L40S"}}}
```

If synthesis fails after streaming started, the last line is
`{"type":"error","error_code":"...","message":"..."}` instead of `done`. A client must treat a
body that ends without `done` or `error` as a dropped connection.

**Whole-file response** (`200`): `{"status": "success", "audio_base64": <WAV>, "format": "wav", "sample_rate": 48000, "metrics": {...}}`.

**Errors before any audio** return an HTTP status with an `error` message body:

| Status | Codes |
|---|---|
| `400` | `INVALID_PARAM`, `TEXT_TOO_LONG`, `TEXT_TOO_LONG_FOR_BATCH`, `REF_AUDIO_TOO_LARGE`, `REF_AUDIO_INVALID_BASE64`, `REF_AUDIO_UNREADABLE`, `REF_AUDIO_TOO_SHORT`, `REF_AUDIO_TOO_LONG` |
| `500` | `INFERENCE_ERROR` |
| `503` | `CUDA_OOM` (the container is replaced; retrying is safe) |

Closing the connection mid-stream cancels the synthesis.

### 4.3. Examples

```bash
URL=https://<workspace>--voice-cloning-voicecloning-web.modal.run
AUTH="Authorization: Bearer $MODAL_PROXY_TOKEN_ID.$MODAL_PROXY_TOKEN_SECRET"

curl -H "$AUTH" "$URL/health"

REF=$(base64 -i voice.wav | tr -d '\n')
curl -N -H "$AUTH" -H "Content-Type: application/json" \
  -d "{\"text\": \"Xin chào, đây là giọng đọc thử.\", \"ref_audio_base64\": \"$REF\", \"seed\": 42}" \
  "$URL/clone"
```

Python streaming client:

```python
import base64
import json

import httpx


def stream_clone(url: str, token: str, text: str, ref_audio_b64: str) -> bytes:
    """Return the whole PCM16 stream; play each chunk as it arrives in a real client."""
    pcm = bytearray()
    payload = {"text": text, "ref_audio_base64": ref_audio_b64, "language": "vi"}
    with httpx.stream(
        "POST",
        f"{url}/clone",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
        timeout=httpx.Timeout(10.0, read=None),  # cold starts can take minutes
    ) as response:
        if response.status_code != 200:
            response.read()
            raise RuntimeError(response.json())
        for line in response.iter_lines():
            if not line:
                continue
            message = json.loads(line)
            if message["type"] == "audio":
                pcm += base64.b64decode(message["chunk"])
            elif message["type"] == "error":
                raise RuntimeError(f"{message['error_code']}: {message['message']}")
            elif message["type"] == "done":
                return bytes(pcm)
    raise RuntimeError("stream ended without a done message")
```

---

## 5. Things to Check on the First Deploy

* **Cold start time:** the first request after scale-to-zero waits for the container start.
  Measure it with `GET /health` and decide whether `min_containers=1` is worth its cost for
  Voice Chat.
* **Long streams and the 150 s web limit:** Modal documents a 150 s HTTP limit for web
  endpoints. A stream sends its first line within seconds, but confirm with a 1500-character
  request that a stream longer than 150 s is not cut off.
* **Line-by-line delivery:** confirm that `audio` lines arrive while synthesis runs (watch the
  `curl -N` output), not all at the end.
* **`runtime` in `done.metrics`:** `compile_active` should be `true` and `gpu_name` should be the
  L40S.
