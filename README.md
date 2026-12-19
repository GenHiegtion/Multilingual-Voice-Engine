# 🎙️ Voice-Engine

**Voice-Engine** is a high-fidelity multilingual Text-to-Speech (TTS) system producing 48kHz studio-grade audio, powered by the open-weights **VoxCPM2** (2B parameter) architecture from OpenBMB.

---

## 🌟 Key Features

- 💻 **Modular CLI Suite**: Generate speech, design voices with text prompts, clone audio, or batch-process sentences directly from your terminal.
- 🚀 **FastAPI REST Server**: Fully non-blocking and OpenAI-compatible (`/v1/audio/speech`), with support for standard WAV output and low-latency raw PCM streaming (`audio/pcm`).
- 🎨 **Interactive Web UI**: Modern 5-tab Gradio Studio interface for synthesis, voice design, cloning, continuation, and system diagnostics.
- 📁 **Project-Local Model Support**: Loads offline model checkpoints directly from `./models/voxcpm` inside the project root.
- ⚡ **Device-Aware Engine**: Auto-resolves hardware priorities (`NVIDIA CUDA` ➔ `Apple Silicon MPS` ➔ `CPU`) and ensures `torch.compile` is only enabled on CUDA to prevent MPS/CPU crashes.
- 🛡️ **Fail-Fast Error Handling**: Translates MPS runtime failures into clear error structures instead of silently degrading or causing memory overflows.
- 🏃 **One-Command Runner**: Launch the Web UI or API server instantly using `./scripts/run.sh`.

---

## 🌐 Languages

Voice-Engine is multilingual by design: VoxCPM2 detects the language from the input text itself, so no language tag is needed and a single request can mix languages (code-switching).

According to the [VoxCPM2 model card](https://huggingface.co/openbmb/VoxCPM2), the model supports **30 languages**:

> Arabic, Burmese, Chinese, Danish, Dutch, English, Finnish, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Khmer, Korean, Lao, Malay, Norwegian, Polish, Portuguese, Russian, Spanish, Swahili, Swedish, Tagalog, Thai, Turkish, Vietnamese

plus Chinese dialects: 四川话, 粤语, 吴语, 东北话, 河南话, 陕西话, 山东话, 天津话, 闽南话.

### The `language` parameter

`language` is **not sent to the model**. It only selects the punctuation and abbreviation rules Voice-Engine uses to split text into sentences and blocks before synthesis.

- **`auto`** (default): works for text in any language the model supports. It combines the sentence rules of all languages listed below.
- **Explicit codes**: `en`, `vi`, `zh`, `fr`, `es`, `pt`, `hi`, `ar` apply that language's sentence rules only, which avoids splitting on another language's abbreviations. Any other code is rejected with `400`.

Sentence-ending marks that none of these languages use, such as Burmese `။` or Khmer `។`, are not recognized yet. Text in those scripts still synthesizes under `auto`, but it is split into fewer, longer blocks.

---

## 📋 Streaming Speech & Tag-Aware Chunking Contract

Voice-Engine includes a 2-stage chunking and audio stitching pipeline (`StreamingChunker` in `core/text.py` & `AudioJoinerStream` in `core/audio_joiner.py`) designed for low-latency, natural-cadence speech synthesis:

### Input Contract
- **Style Instructions `(style)`**:
  - ASCII parentheses `( )` at the **beginning of a sentence or block** represent delivery style instructions (e.g. `(cheerful)`, `(whispering)`).
  - The chunker emits a warning if non-ASCII characters appear inside style tags.
  - Parentheses in the middle of a sentence are preserved as standard text. Full-width CJK parentheses `（ ）` are always treated as standard text.
- **Auditory Tags `[tag]`**:
  - Tags in square brackets `[ ... ]` represent non-speech vocalizations. Use the official VoxCPM2 tag names exactly as documented in the [VoxCPM cookbook](https://voxcpm.readthedocs.io/en/latest/cookbook.html): `[laughing]`, `[sigh]`, `[Uhm]`, `[Shh]`, `[Question-ah]`, `[Question-ei]`, `[Question-en]`, `[Question-oh]`, `[Surprise-wa]`, `[Surprise-yo]`, `[Dissatisfaction-hnn]`.
  - Legacy tags kept from earlier versions (not in the official table, effect unverified): `[gasp]`, `[pant]`, `[groan]`, `[snicker]`, `[cough]`, `[yawn]`, `[giggle]`, `[clear-throat]`, `[screaming]`, `[whispering]`, `[crying]`.
  - Tag names are not remapped (`[laugh]` is *not* converted to `[laughing]`); only letter case is canonicalized (`[Laughing]` ➔ `[laughing]`, `[uhm]` ➔ `[Uhm]`). Unknown tags are stripped and logged (configurable). Max 2 tags per sentence.
- **Language Parameter `lang`**:
  - Default: `"auto"` (unifies lookahead and segmentation rules across all supported scripts).
  - Explicit: `en`, `ar`, `es`, `fr`, `hi`, `pt`, `vi`, `zh`. Segmentation rules only; see [Languages](#-languages).

### Output Contract
- **Format**: Raw PCM 16-bit signed, Little-Endian, Mono (`audio/pcm`).
- **Sample Rate**: Dynamically read from the model (`model.tts_model.sample_rate`, default 48,000 Hz). Stateful on-the-fly resampling supported via `output_sample_rate`.
- **Latency & Chunking Profile**:
  - **First Block**: Committed once the sentences reach an estimated **3s**, so a short greeting is never a block of its own. Audio still streams patch by patch within a block, so a longer first block does not delay the first sound.
  - **Subsequent Blocks**: Consecutive sentences of the same style are merged into one block of up to **16s** (one model call), ending early at a paragraph break or style change.
  - **Runaway Guard**: Each block's generation is capped at 2× its estimated duration (minimum 3s); a block that hits the cap is logged and reported as `capped` in streaming metrics.
  - **Acoustic Padding & Smoothing**: 20–30ms silence boundary padding, 200ms tail buffer, 5–10ms micro-fade transitions, and configurable pauses (soft: 100ms, sentence: 200ms, paragraph: 350ms, end: 0ms).

## 📂 Project Architecture

```
voice-engine/
├── models/                     # Offline model storage (git-ignored)
│   └── voxcpm/                 # VoxCPM2 local checkpoint directory
├── eval/                       # Remote quality evaluation (not part of the package, see eval/README.md)
│   ├── backends/               # RunPod Serverless & Modal backends
│   ├── suites/                 # TOML evaluation suites
│   ├── metrics.py              # Objective audio metrics
│   ├── report.py               # Side-by-side HTML listening report
│   └── runner.py               # Suite runner
├── scripts/                    # Development & quality automation
│   ├── check.sh                # Auto-format, lint, run tests, and clean cache
│   └── run.sh                  # Quick launcher script (Web UI / API)
├── src/
│   └── voice_engine/
│       ├── __init__.py         # Public library interface
│       ├── core/               # Engine, device management & audio processing
│       │   ├── __init__.py
│       │   ├── config.py       # Configuration & model path resolution
│       │   ├── device.py       # Device selection & MPS safe inference
│       │   ├── engine.py       # VoiceEngine synchronous core engine
│       │   ├── audio.py        # Audio formatting, PCM/WAV conversion & time-stretch
│       │   ├── audio_joiner.py # AudioJoinerStream: block stitching, padding, fades & pauses
│       │   ├── text.py         # StreamingChunker: tag-aware sentence chunking & normalization
│       │   ├── voxcpm_adapter.py # VoxCPM inference wrapper with per-block locking & prompt cache
│       │   ├── stream_stats.py # Streaming delivery metrics (pacing, underruns, pre-buffer)
│       │   ├── exceptions.py   # Error hierarchy
│       │   ├── logging.py      # Centralized logging configuration
│       │   ├── runtime_info.py # GPU, driver, library versions & compile state in metrics
│       │   └── recorder.py     # Session recording & metadata persistence
│       ├── serving/            # Platform-neutral Voice Cloning service for deployment workers
│       │   ├── errors.py       # ServingError
│       │   ├── request.py      # Request validation & error codes
│       │   ├── ref_audio.py    # Reference clip normalization (ffmpeg) & LRU cache
│       │   ├── pcm_stream.py   # PCM16 encoding & background generation thread
│       │   ├── gpu.py          # CUDA OOM detection & recovery
│       │   ├── messages.py     # Typed stream messages (meta/audio/done/error) & whole-file result
│       │   └── service.py      # CloneService: stream & whole-file flows
│       ├── cli/                # Command-Line Interface
│       │   ├── __init__.py
│       │   └── main.py         # Typer CLI application
│       ├── api/                # REST API Server
│       │   ├── __init__.py
│       │   ├── app.py          # FastAPI application & exception handlers
│       │   ├── server.py       # Server launcher
│       │   ├── schemas.py      # Pydantic request/response schemas
│       │   ├── stream.py       # Async PCM streaming with cancellation on client disconnect
│       │   └── routes/         # Speech, voice & health route modules
│       └── ui/                 # Web Interface
│           ├── __init__.py
│           ├── app.py          # Gradio Studio UI entrypoint
│           └── tabs/           # Modular tab components
│               ├── __init__.py
│               ├── tts.py      # Tab 1: Standard TTS
│               ├── design.py   # Tab 2: Voice Design
│               ├── clone.py    # Tab 3: Fast Voice Clone
│               ├── continuation.py # Tab 4: Ultimate Clone
│               └── diagnostics.py  # Tab 5: Settings & Hardware Info
├── tests/                      # Automated test suite (mirrors src/)
│   ├── conftest.py             # Fixtures & mock objects
│   ├── core/                   # Core engine, audio & recorder tests
│   ├── api/                    # REST API endpoint tests
│   ├── cli/                    # CLI command tests
│   ├── serving/                # Voice Cloning service tests
│   ├── eval/                   # Evaluation suite & backend tests
│   └── ui/                     # UI components & tab tests
├── pyproject.toml              # Build config & dependency definitions
└── README.md
```

---

## 📦 Quick Start

### 1. Setup Environment
```bash
# Clone the repository
git clone https://github.com/GenHiegtion/Multilingual-Voice-Engine.git
cd Multilingual-Voice-Engine

# Install dependencies (requires Python >=3.12, <3.13)
uv sync --all-extras
```

### 2. Launch
```bash
# Launch Unified Fullstack Server (Gradio Web UI + REST API on port 8000)
./scripts/run.sh

# Or launch Headless REST API only (without Web UI, ideal for Docker)
./scripts/run.sh api

# Or launch Standalone Gradio Web UI (port 7860)
./scripts/run.sh ui

# Or check hardware and device configuration
./scripts/run.sh info
```

---

## 💾 Model Weights & Offline Storage

VoxCPM2 is a 2B parameter model (~4.5 GB). Voice-Engine prioritizes loading weights directly from the local `./models/voxcpm` directory.

To download the checkpoint into the local folder:
```bash
uv run voice-engine download

# Or pick another HuggingFace repo / target directory
uv run voice-engine download --model-id openbmb/VoxCPM2 --target-dir models/voxcpm
```

If no local checkpoint is found and `AUTO_DOWNLOAD=true` (the default), the weights are fetched on first load.

When files exist in `./models/voxcpm`, Voice-Engine runs 100% offline without contacting external networks.

With `ENGINE_BACKEND=audiocpp` the engine loads the same weights converted to GGUF (original dtypes, not quantized) from `AUDIOCPP_MODEL_PATH` instead, and `MODEL_NAME` and `LOAD_DENOISER` are not used. Block chunking, anchor chaining and the voice prompt cache work the same on both runtimes. Building the extension is described in [native/README.md](native/README.md).

---

## 💻 CLI Usage

The `voice-engine` CLI provides commands for all TTS workflows:

### Hardware & Environment Diagnostics
```bash
uv run voice-engine info
```

### Servers
```bash
# REST API + Web UI on API_HOST:API_PORT (add --no-ui for API only, --reload for development)
uv run voice-engine serve --host 0.0.0.0 --port 8000

# Standalone Gradio Web UI (add --share for a public Gradio link)
uv run voice-engine demo --port 7860
```

All synthesis commands also accept `--cfg` (default `2.0`), `--timesteps` (default `10`) and `--seed`.

### Voice Design (Natural Language Description)
```bash
uv run voice-engine design \
  --text "Welcome to Voice-Engine, your offline neural speech synthesis tool." \
  --control "A warm, articulate female radio broadcaster speaking clearly" \
  --lang en \
  -o outputs/design_sample.wav
```

### Voice Cloning
```bash
# Fast Reference Audio Cloning
uv run voice-engine clone \
  --text "This speech was synthesized using the cloned characteristics of your audio." \
  --ref sample_voice.wav \
  --lang en \
  -o outputs/cloned.wav

# Ultimate Cloning (with exact transcript for maximum continuation fidelity)
uv run voice-engine clone \
  --text "Continuing smoothly from where the sample audio finished..." \
  --ref sample_voice.wav \
  --prompt-text "Verbatim text spoken in sample_voice.wav" \
  --lang en \
  -o outputs/continuation.wav
```

### Batch Synthesis
```bash
uv run voice-engine batch \
  --input texts.txt \
  --output-dir ./batch_out/ \
  --lang en \
  --control "Professional audiobook narrator"

# Batch cloning from a reference clip, slightly faster speech
uv run voice-engine batch \
  --input texts.txt \
  --output-dir ./batch_out/ \
  --ref sample_voice.wav \
  --speed 1.1
```

---

## 🚀 REST API Reference

The FastAPI service exposes OpenAI-compatible and dedicated voice endpoints.

Interactive documentation: `http://localhost:8000/docs`

### Endpoints

#### 1. System Health Check
`GET /health` (Non-blocking, responds in <100ms even during active inference):
```bash
curl http://localhost:8000/health
```

`GET /v1/models` lists the available model in OpenAI format.

#### 2. OpenAI-Compatible Speech Synthesis
`POST /v1/audio/speech`

`voice` is used as a natural-language voice description; the OpenAI default `"alloy"` means no description. Optional fields: `speed` (WAV output only), `cfg_value`, `timesteps`, `seed`.

**Standard WAV Output:**
```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voice-engine",
    "input": "Hello world, this is Voice-Engine.",
    "language": "en",
    "voice": "alloy",
    "stream": false
  }' \
  --output speech.wav
```

**Low-Latency PCM Streaming:**
When `stream: true`, the server returns raw `int16` mono PCM bytes with `Content-Type: audio/pcm`. The sample rate (48kHz by default) is sent in the `X-Audio-Sample-Rate` header:
```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voice-engine",
    "input": "Real-time streaming text...",
    "language": "en",
    "stream": true
  }' \
  --output stream.pcm
```

#### 3. Voice Design
`POST /v1/voice/design`
```bash
curl -X POST http://localhost:8000/v1/voice/design \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Greetings from our newly synthesized voice!",
    "voice_description": "Friendly male podcast host with energetic delivery",
    "language": "en"
  }' \
  --output design.wav
```

#### 4. Voice Clone Upload
`POST /v1/voice/clone` (Multipart form upload):
```bash
curl -X POST http://localhost:8000/v1/voice/clone \
  -F "audio_file=@reference.wav" \
  -F "text=Speech generated using uploaded voice." \
  -F "language=en" \
  --output clone.wav
```

Optional form fields: `prompt_text` (transcript of the reference audio, enables Ultimate Cloning), `voice_description`, `speed`, `cfg_value`, `timesteps`, `seed`, and `stream=true` for raw PCM output.

#### 5. Batch Synthesis
`POST /v1/batch` synthesizes several texts in one request and returns each result as base64-encoded WAV:
```bash
curl -X POST http://localhost:8000/v1/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["First sentence.", "Second sentence."],
    "voice_description": "Calm documentary narrator",
    "language": "en"
  }'
```

### HTTP Error Mapping

| Exception | HTTP Status | Description |
|---|:---:|---|
| `UnsupportedLanguageError` | `400` | Language code is not `auto` or one of the codes with sentence rules (`en`, `vi`, `zh`, `fr`, `es`, `pt`, `hi`, `ar`) |
| `InferenceTimeoutError` | `408` | Synthesis exceeded `REQUEST_TIMEOUT` threshold |
| `AudioTooLongError` | `413` | Text length exceeds safety limit `MAX_AUDIO_SECONDS` |
| `MPSRuntimeError` | `500` | Apple Silicon MPS hardware runtime failure (fail-fast) |
| `VoiceEngineError` | `500` | Any other engine error (e.g. model not found, warmup failure) |

---

## 🛠️ Code Quality & Testing

All code formatting, linting, and automated testing are unified into a single script:

```bash
./scripts/check.sh
```

This script automatically:
1. Formats `src/` and `tests/` using Ruff (which natively enforces the Black formatting standard).
2. Fixes and validates lint rules on `src/` and `tests/`.
3. Runs the full test suite under `tests/`.
4. Automatically cleans up `.pytest_cache` and `.ruff_cache` temporary directories.

> **Note on Ruff vs Black**: Ruff's formatter was designed from the ground up as a 100% compatible drop-in replacement for Black, executing 10-100x faster in Rust. Running Black alongside Ruff is redundant.

---

## ⚙️ Configuration Options (`.env`)

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `models/voxcpm` | Local checkpoint directory or HuggingFace repo ID (e.g. `openbmb/VoxCPM2`) |
| `AUTO_DOWNLOAD` | `true` | Download the weights automatically when no local checkpoint is found |
| `DEVICE` | `auto` | Execution device priority: `auto` (CUDA -> MPS -> CPU), `cuda`, `mps`, or `cpu` |
| `ENGINE_BACKEND` | `pytorch` | Model runtime: `pytorch` (VoxCPM) or `audiocpp` (same VoxCPM2 weights in GGUF on audio.cpp, no PyTorch; needs the extension from [native/](native/README.md)) |
| `AUDIOCPP_MODEL_PATH` | `models/voxcpm2-gguf/VoxCPM2-GGUF/voxcpm2-orig.gguf` | `audiocpp` only: GGUF checkpoint, downloaded from the pinned repository when missing and `AUTO_DOWNLOAD=true` |
| `AUDIOCPP_THREADS` | `4` | `audiocpp` only: CPU threads for the parts audio.cpp runs on the CPU |
| `LOAD_DENOISER` | `false` | Enable post-processing denoiser module |
| `RECORD_SESSIONS` | `true` | Save audio output and metadata to disk (set `false` on production) |
| `CLONE_CHAIN_CONTEXT` | `true` | Voice Cloning: continue text blocks from earlier generated audio for consistent voice across blocks |
| `CLONE_CHAIN_MODE` | `anchor` | `anchor`: every block continues from one fixed healthy block (≥2.5s) of the same style, so the voice does not drift over long texts. `previous`: continue from the block before (older behaviour) |
| `MAX_AUDIO_SECONDS` | `300` | Maximum audio duration threshold |
| `MAX_TEXT_CHARS_STREAM` | `1500` | Voice Cloning service: maximum text length (characters) for a streaming request |
| `MAX_TEXT_CHARS_BATCH` | `500` | Voice Cloning service: maximum text length (characters) for a whole-file request |
| `REF_CACHE_MAX` | `32` | Voice Cloning service: normalized reference clips kept on disk (least recently used are removed) |
| `OUTPUT_DIR` | `./outputs` | Directory for saving audio records and outputs |
| `REQUEST_TIMEOUT` | `120.0` | API request timeout threshold in seconds |
| `API_HOST` | `0.0.0.0` | Host IP to bind API server |
| `API_PORT` | `8000` | Port number to bind API server |
| `UI_ENABLED` | `true` | Mount Gradio Web UI at server root (`/`) |
| `UI_HOST` | `127.0.0.1` | Host address for standalone Gradio UI |
| `UI_PORT` | `7860` | Port number for standalone Gradio UI |

---

## 📄 License

This software is released under the **Apache-2.0** License.
The VoxCPM2 model architecture and weights are developed by OpenBMB.
