# voxcpm_audiocpp

Python extension that runs VoxCPM2 on [audio.cpp](https://github.com/0xShug0/audio.cpp) (C++/ggml) instead of PyTorch. The engine uses it when `ENGINE_BACKEND=audiocpp`.

The weights are the same model converted to GGUF with their original dtypes (not quantized). Block chunking, anchor chaining and the voice prompt cache stay in Python and work as they do on the PyTorch path. The extension only replaces the model runtime:

| Python call | What it does |
|---|---|
| `Model(model_path, backend, device, threads, max_prompt_seconds)` | Loads the GGUF on `cuda`, `metal`, `cpu` or `auto` |
| `Model.encode_prompt(reference_audio, prompt_audio, prompt_text)` | Encodes the voice clips (mono float32 at `encoder_sample_rate`) into a `Prompt` |
| `Prompt.continued(prompt_text, features)` | Same reference voice, continuing from earlier latents (anchor chaining) |
| `Model.generate(text, prompt, steps, cfg, seed, min_tokens, max_tokens, on_audio)` | Streams audio pieces to `on_audio` (return `False` to stop) and returns one latent patch per step |

The GIL is released while the model runs.

## Pinned versions

| What | Value |
|---|---|
| audio.cpp commit (`AUDIOCPP_COMMIT`) | `95598c89c80d8de3f455f2270d62a48317670d66` |
| GGUF repository | `audio-cpp/audio.cpp-gguf`, file `VoxCPM2-GGUF/voxcpm2-orig.gguf` |
| GGUF revision | `6cfb9fb92f11caa4c99665eff95f9ed44daad818` (set in `voice_engine/core/engine.py`) |

The extension uses audio.cpp's internal C++ API, which can change between commits. Change the commit and the GGUF revision together, and rebuild and test on a GPU when you do.

## Build

Needs CMake ≥ 3.20, a C++17 compiler, Python 3.12 and, for the GPU build, the CUDA toolkit (a `devel` image, not `runtime`).

```bash
git clone https://github.com/0xShug0/audio.cpp /opt/audiocpp
git -C /opt/audiocpp checkout 95598c89c80d8de3f455f2270d62a48317670d66
git -C /opt/audiocpp submodule update --init --recursive

# NVIDIA GPU (L40S is compute capability 8.9)
AUDIOCPP_SOURCE_DIR=/opt/audiocpp \
CMAKE_ARGS="-DENGINE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89" \
  uv pip install ./native
```

Model specs are compiled into the library (`AUDIOCPP_DEPLOYMENT_BUILD`), so no `model_specs/` directory is needed at run time. CPU kernels are built portable (`ENGINE_ENABLE_NATIVE_CPU=OFF`), because the image is usually built on another machine than the one that runs it.

On macOS without OpenMP, add `-DENGINE_ENABLE_OPENMP=OFF -DGGML_OPENMP=OFF` to `CMAKE_ARGS`. A CPU-only build there is useful only to check that the extension compiles. Synthesis is tested on a GPU host.

## Run

```bash
ENGINE_BACKEND=audiocpp DEVICE=cuda uv run voice-engine serve --no-ui
```

Without `AUDIOCPP_MODEL_PATH` pointing at an existing file, the GGUF (~5 GB) is downloaded into `models/voxcpm2-gguf/` on first load when `AUTO_DOWNLOAD=true`. A container that runs only this backend does not need PyTorch or VoxCPM: the engine and the serving layer do not import them on this path.

## Known limits

- After a CUDA out-of-memory error there is no PyTorch allocator to empty, so the service reports itself unhealthy and the process is replaced.
- `LOAD_DENOISER` has no effect on this backend.
