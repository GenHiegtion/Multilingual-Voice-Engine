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
| `src/tts_console/`, `src/modal_console.py` | this branch only | Test console: a separate CPU app with a web page that warms the GPU app on demand and shows its state and cost (section 3.2) |

Changes to request handling go to `main` and reach this branch by merging `main`, then
redeploying.

### 1.1. Image

Modal builds the image itself; there is no Docker Hub step. The model runs on audio.cpp (C++/ggml,
`ENGINE_BACKEND=audiocpp`), not PyTorch: same VoxCPM2 weights, same block chunking, anchor chaining
and prompt cache, and no `torch.compile` at start-up. Measured against PyTorch on the same L40S
(2026-12-19): cold start about 8 s instead of about 80 s, real-time factor 0.16 instead of 0.43,
and no audible difference with chained blocks.

1. `nvidia/cuda:12.9.2-devel-ubuntu24.04` with Python 3.12, plus git, cmake, ninja, gcc 14,
   `libgomp1`, `ffmpeg` and `libsndfile1` (ffmpeg normalizes reference clips).
2. audio.cpp at the pinned commit, with its submodules.
3. `voice_engine`'s runtime dependencies without torch and VoxCPM (`ENGINE_PACKAGES` in
   `src/modal_app.py`; keep it in step with `pyproject.toml`).
4. The VoxCPM2 GGUF at the pinned revision (`voxcpm2-orig.gguf`, original dtypes) is downloaded
   into `/models`.
5. The `voxcpm_audiocpp` extension (`native/`) is compiled against that audio.cpp for the L40S
   (CUDA, sm_89), with the options of audio.cpp's official CUDA image.
6. The `voice_engine` package and `modal_web.py` are added last, so a Python change rebuilds only
   that layer. A change in `native/` rebuilds the extension (a few minutes).

Runtime environment: `ENGINE_BACKEND=audiocpp`, `AUDIOCPP_MODEL_PATH=/models/VoxCPM2-GGUF/voxcpm2-orig.gguf`,
`AUDIOCPP_THREADS=4`, `AUTO_DOWNLOAD=false`, `DEVICE=cuda`, `RECORD_SESSIONS=false`,
`TQDM_DISABLE=1`, `HF_HUB_OFFLINE=1`.

### 1.2. Resources and Scaling

All settings are constants at the top of `src/modal_app.py`.

| Setting | Value | Why |
|---|---|---|
| GPU | `L40S` (48 GB, Ada) | Same architecture as the RTX 4090 used on RunPod, enough memory bandwidth for real-time streaming |
| Region | `us` | Near the orchestrator and LLM in Virginia. Without it Modal may place the GPU in Asia; costs a regional surcharge |
| CPU / memory | 4 cores / 16 GiB | Model load, ffmpeg and the audio.cpp CPU threads |
| Inputs per container | 1 | One synthesis per GPU; a second concurrent request starts another container |
| `min_containers` | 0 | Scale to zero while testing: no cost without traffic |
| `scaledown_window` | 30 s | A container stays warm 30 s after its last request. Idle time is billed like busy time, but a request after the window waits for a cold start (about 10 s, also billed) |
| `max_containers` | 2 | Cost guard while testing |
| `timeout` | 600 s | Per request |
| `startup_timeout` | 300 s | Cold start: model load and warm-up |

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
changes `src/**` (except the test console), `pyproject.toml` or `uv.lock`; pushes that touch only
docs, eval, tests or the console do not deploy. "Run workflow" on the Actions tab redeploys without a new commit.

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

The test console (section 3.2) makes the same change from a web page and turns it off again on a
timer.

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

### 3.2. Test Console

A separate Modal app, `voice-cloning-console`, serves a password-protected page for test sessions.
It runs on a fraction of a CPU core, scales to zero, and never touches the GPU image.

**What the page does**

* **Warm up:** sets `min_containers` to 1, 2 or 3 on the GPU app, so that many containers start
  right away (the cold start still takes about 10 seconds), and keeps them for 15 min to 4 hours.
  If the count is above `max_containers`, the maximum is raised to match for the warm-up and
  put back when it ends. The page shows a countdown, the auto-off time, and an estimate of the
  GPU cost so far and until the end. **+30 min** extends the timer.
* **Turn off now:** shown whenever a GPU container runs, whether a warm-up or a request started
  it. It sets `min_containers = 0`, then stops every container of the GPU app the way
  `modal container stop --graceful` does: a request in progress finishes first. Without it, a
  container started by a request stops by itself after the idle window (`scaledown_window`,
  30 s). The SDK has no public call for this, so `src/modal_console.py` uses the same internal
  calls as the Modal CLI; recheck it after upgrading the `modal` package.
* **Auto-off:** a warm-up always has an end time. `enforce_timer` runs every 5 minutes and sets
  `min_containers = 0` once it passes, even when no one has the page open; the containers then
  stop after the idle window. A minimum above 0 set elsewhere (the CLI command above) gets a
  60-minute auto-off the next time the timer runs.
* **Most GPUs when busy:** sets `max_containers` to 1, 2 or 3, the ceiling Modal scales up to
  when requests pile up. A deploy of the GPU app restores the value in `src/modal_app.py`.
  `scaledown_window` and `buffer_containers` are not on the page; change them in
  `src/modal_app.py` or with the CLI command above.
* **Status:** Off, Starting, Ready or Busy, with the number of ready, starting and busy containers
  and queued requests. The page refreshes every 5 seconds while the tab is visible. Reading the
  state uses the Modal control plane, so it neither wakes a container nor resets its idle timer.
* **Usage** (last hour, 24 hours or 7 days): requests that succeeded, failed or timed out;
  end-to-end latency and execution time (p50, p90, p99); container starts and start failures;
  startup time, GPU utilization, CPU and memory per container.
* **Cost:** billed cost of the GPU app and the console over the last 24 hours and this month
  (UTC), split by resource (L40S, CPU, memory). Modal bills complete hours, so the current hour
  is missing; the figures refresh every 15 minutes.
* **Endpoint check:** on request, calls `GET /health` with the proxy token and shows the runtime
  info. This is a real request: when no GPU runs it starts one and waits for the cold start
  (about 10 seconds, billed like any request); the page says so beforehand and counts the wait.
* **Activity:** the last 30 actions, with who did them and when, including failed endpoint checks
  and turn-offs. Actions of the auto-off timer are marked with a dot.

Every deploy of the GPU app (including the automatic one from GitHub Actions) restores
`min_containers = 0`; the console then drops its timer.

**Setup** (once). The page and the timer read their settings from a Modal Secret named
`voice-cloning-console`, uploaded from `.env.console` (git-ignored; template
`.env.console.example`):

| Key | Required | Meaning |
|---|---|---|
| `CONSOLE_USERNAME`, `CONSOLE_PASSWORD` | password yes | What the sign-in form on the page asks for. User name defaults to `admin` and appears in the activity log; the password needs at least 12 characters, otherwise sign-in and every request get `503` |
| `VOICE_CLONING_URL` | no | Endpoint URL from section 3 (`MODAL_URL` in `eval/.env`), for the endpoint check |
| `MODAL_PROXY_TOKEN_ID`, `MODAL_PROXY_TOKEN_SECRET` | no | Proxy token from section 2 (the same pair as in `eval/.env`), for the endpoint check |
| `GPU_HOURLY_USD` | no | GPU price per hour for the warm-up estimate, default `1.95` (L40S) |

The console needs no API token: code running on Modal is already signed in to its workspace.
Do not add `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` (the GitHub Actions deploy token) to this
secret.

```bash
cp .env.console.example .env.console   # then fill in the values
uv run --extra modal modal secret create voice-cloning-console --from-dotenv .env.console --force
```

`--force` replaces an existing secret, so the same command applies later changes; a running
console picks them up when its container next starts (or redeploy it). The secret then appears
on the Modal dashboard under **Secrets** in the main menu (not under Settings). Then deploy:

```bash
uv run --extra modal modal deploy src/modal_console.py
```

The command prints the page URL, of the form
`https://<workspace>--voice-cloning-console-web.<region>.modal.run` (the region part, such as
`us-east`, may be absent). The page opens on a sign-in form; signing in keeps you signed in for
7 days in that browser, until **Sign out** or a change of `CONSOLE_PASSWORD`, which ends every
session. Five wrong passwords in 5 minutes pause sign-in for the rest of those 5 minutes.
GitHub Actions deploys only the GPU app; redeploy the console by hand
after changing `src/tts_console/` or `src/modal_console.py`.

**Cost of the console itself:** the page container (0.25 CPU core) stays up 5 minutes after the
last page refresh, and the timer runs for a few seconds every 5 minutes, together a few cents a
month. The cost panel lists it as `voice-cloning-console`.

**When something looks wrong**

* `Console password is not configured`: `CONSOLE_PASSWORD` in the secret is missing or shorter
  than 12 characters. Fix `.env.console`, then run both commands above again (secret, then deploy).
* `Could not read ...: NotFoundError`: the GPU app `voice-cloning` is not deployed.
* `Billing report unavailable`: the workspace cannot read billing reports; the rest of the page
  still works.
* Logs: `uv run --extra modal modal app logs voice-cloning-console`.

## 4. HTTP API

Every request needs the proxy token, either as `Modal-Key` / `Modal-Secret` headers or as
`Authorization: Bearer <token-id>.<token-secret>`. Requests without it get `401`.

### 4.1. `GET /health`

```json
{"status": "ok", "runtime": {"engine": "audio.cpp", "model_load_seconds": 2.1, "weights": "voxcpm2-orig.gguf", "backend": "...", "gpu_name": "NVIDIA L40S", "sample_rate": 48000}}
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
        timeout=httpx.Timeout(10.0, read=None),  # the first bytes wait for a cold start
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
  The console's usage panel shows the measured startup time; use it to decide whether
  `min_containers=1` is worth its cost for Voice Chat.
* **Long streams and the 150 s web limit:** Modal documents a 150 s HTTP limit for web
  endpoints. A stream sends its first line within seconds, but confirm with a 1500-character
  request that a stream longer than 150 s is not cut off.
* **Line-by-line delivery:** confirm that `audio` lines arrive while synthesis runs (watch the
  `curl -N` output), not all at the end.
* **`runtime` in `done.metrics`:** `compile_active` should be `true` and `gpu_name` should be the
  L40S.
