# eval/: remote quality evaluation

Runs fixed suites (texts × voices × seeds × request variants) against a **deployed** engine,
saves every WAV, computes objective metrics and writes a side-by-side listening page.
Nothing here loads the model; synthesis runs on the backend (RunPod Serverless or Modal).

`eval/` is not part of the `voice_engine` package and is not copied into deployment images
(`Dockerfile.runpod` copies only `src/`; the Modal image adds only `voice_engine` and
`modal_web`). It uses only dependencies the project already has.

## Setup

1. Credentials in `eval/.env` (git-ignored) or your shell, for the backends you use:
   ```
   # --backend runpod (default)
   RUNPOD_API_KEY=...
   RUNPOD_ENDPOINT_ID=...

   # --backend modal: the URL printed by modal deploy, and a proxy token
   MODAL_URL=https://YOUR-WORKSPACE--voice-cloning-voicecloning-web.modal.run
   MODAL_PROXY_TOKEN_ID=wk-...
   MODAL_PROXY_TOKEN_SECRET=ws-...
   ```
2. Reference clips in `eval/voices/` (git-ignored), e.g. `eval/voices/anya_2.mp3`.

## Commands

```bash
# Run a suite, then write <run>/report.html
uv run python -m eval run eval/suites/baseline.toml --out eval/runs/baseline

# The same suite on the Modal deployment
uv run python -m eval run eval/suites/baseline.toml --backend modal --out eval/runs/baseline-modal

# Only some cases or variants; re-running into the same --out resumes and skips finished jobs
uv run python -m eval run eval/suites/baseline.toml --out eval/runs/baseline --case tags

# Compare runs (before and after an engine change, or RunPod against Modal)
uv run python -m eval report eval/runs/baseline eval/runs/anchor -o eval/runs/compare.html

# Metrics for existing WAV files, e.g. audio saved by another client
uv run python -m eval analyze path/to/*.wav --no-pitch

# Cold start of a Modal app as a client sees it: waits until the app has scaled to zero, then
# times a cold and a warm request (3 runs, about 2 minutes apart). Default app: MODAL_URL
uv run python -m eval.cold_start
uv run python -m eval.cold_start --url https://<another-app>.modal.run --runs 5
```

## Suites

See `suites/baseline.toml`. Each `[[variants]]` entry is a set of request overrides
(`params`) and optionally a different `endpoint_id`, so two images can be compared in one run.
With `--backend modal`, `endpoint_id` is the app URL instead of a RunPod endpoint ID.
Both deployments reject unknown request fields, so a new knob needs service support first.

## Metrics

| metric | meaning |
|---|---|
| `rms_drift_db`, `hf_drift_db` | last third minus first third of 5 s windows: loudness and share of energy above 6 kHz. Large values mean the voice drifts over the clip |
| `rms_spread_db` | loudest minus quietest window |
| `f0_window_sd_st`, `f0_range_st` | pitch jumps between windows; average pitch range inside a window (low = flat) |
| `patches_per_char` | audio length per spoken character (160 ms patches); normal ≈ 0.3, > 0.8 suggests a runaway block |
| `noise_floor_db` | level in pauses |
| `peak`, `clipped_samples` | clipping check |
| `first_audio_s`, `stalls`, `stall_seconds` | streaming as heard by a client: time to first audio (includes queue and cold start) and how often playback would run dry. On Modal a cold start takes about 100 s, so send `GET /health` first when measuring warm latency |
| `max_block_s`, `blocks`, `chained_blocks` | from the engine's per-block report |

Metrics point at likely problems; listen before deciding.

## Adding a backend

Add `backends/<name>.py` with a class that has `name`, `synthesize(SynthesisJob) -> SynthesisResult`
and `close()`, then register it in `backends/__init__.py:make_backend`.
