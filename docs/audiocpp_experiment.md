# Experiment: VoxCPM2 on audio.cpp

Question: does replacing PyTorch with [audio.cpp](https://github.com/0xShug0/audio.cpp) (C++/ggml)
shorten the Modal cold start (about 90-100 s today) without losing speed or voice quality?

This branch only measures. It deploys a separate app, `voice-cloning-audiocpp-test`, and does not
change `voice-cloning`. Do not merge it into `deploy/modal`: a push there redeploys the live app.

| File | Role |
|---|---|
| `src/modal_audiocpp.py` | Modal app: official audio.cpp CUDA image and VoxCPM2 GGUF, both pinned, on an L40S |
| `src/audiocpp_web.py` | `POST /clone` (streaming only) and `GET /health`, same wire format as the live app |
| `eval/cold_start.py` | Times a cold and a warm request on any app with the `/clone` API |

The weights are `voxcpm2-orig.gguf`: original dtypes, converted to GGUF but not quantized.

## Run

Needs the Modal credentials in `eval/.env` and the reference clip `eval/voices/anya_2.mp3`.

```bash
uv run --extra modal modal deploy src/modal_audiocpp.py
```

The first deploy downloads about 8 GB into the image on Modal. It prints the app URL; the proxy
token in `eval/.env` works for both apps.

```bash
TEST_URL=https://<workspace>--voice-cloning-audiocpp-test-<...>.modal.run

# Cold start: 3 cold/warm pairs per app, new app first, then the live one (MODAL_URL)
uv run python -m eval.cold_start --url "$TEST_URL"
uv run python -m eval.cold_start

# Audio to compare by ear, same texts and seeds
MODAL_URL="$TEST_URL" uv run python -m eval run eval/suites/baseline.toml --backend modal --out eval/runs/audiocpp
uv run python -m eval run eval/suites/baseline.toml --backend modal --out eval/runs/pytorch
uv run python -m eval report eval/runs/pytorch eval/runs/audiocpp
```

All requests are billed GPU time. The live app must have no other traffic and `min_containers=0`
while its cold start is measured. Ignore the first run after a deploy, when Modal has not cached
the new image yet.

## Reading the results

- `cold_start_s` is time to first audio on a cold container minus the same on a warm one.
  `model_load_seconds` is the part spent in audio.cpp; the rest is Modal and the first synthesis.
- The text goes to audio.cpp in one piece, without our block chunking and anchor chaining. Judge the
  voice on `greeting_then_body` and `fast_style`; drift in `long_story` says nothing about the runtime.

Continue with a real integration (an engine backend on `main`) only if the cold start falls below
30 s, the warm RTF stays below 1 with margin, and the short cases sound as good as today.

Reference clips are limited to 15 s here (audio.cpp's default encoder size; the live app accepts
30 s). `voxcpm2.audiovae_encoder_sample_capacity` raises the limit if the integration goes ahead.

## Results (2026-12-17)

Measured from a client in Vietnam, L40S on both apps, voice `anya_2`, seeds 11/22/33.

`eval.cold_start`, 3 runs per app:

| | PyTorch (`voice-cloning`) | audio.cpp |
|---|---:|---:|
| Cold start, median (`cold_start_s`) | 77.4 s | 6.2 s |
| First audio on a cold container, median | 79.7 s | 9.2 s |
| First audio on a warm container, median | 1.9 s | 2.4 s |
| Model load in the container | not measured | 2.0 s (7.6 s on the first run after deploy) |

`eval run` with `greeting_then_body` and `fast_style` (6 jobs per app), warm requests only:

| | PyTorch | audio.cpp |
|---|---:|---:|
| Server RTF | 0.41-0.44 | 0.14 |
| Server time to first audio | 0.07 s | 0.05 s |
| Clipped samples | 0 | 0 |

The per-case audio metrics (duration, RMS spread, F0, noise floor) were close. Listening: the
voice quality is the same as PyTorch.

Where the warm first-audio time goes (2026-12-18, `/health` and rejected `/clone` requests, so no
synthesis): 0.5 s round trip, 0.47 s to upload the 145 KB reference clip, and another 0.5 s when
the client opens a new connection. The GPU container ran in `ap-northeast` (Oracle Cloud), while
Modal routes requests through Virginia: no region is pinned.

Decision: integrate audio.cpp on `main` behind an engine setting, keeping the block chunking and
anchor chaining, and pin the GPU to `region="us"` next to the Pipecat orchestrator and the LLM.

## Clean up

```bash
uv run --extra modal modal app stop voice-cloning-audiocpp-test
```
