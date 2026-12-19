"""Tests for the audio.cpp runtime: the adapter, the engine on that backend, and staying free of PyTorch."""

from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from voice_engine.core.audiocpp_adapter import AudioCppAdapter
from voice_engine.core.config import Settings
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import ModelNotFoundError
from voice_engine.core.text import Chunk

SAMPLE_RATE = 48000
ENCODER_RATE = 16000
PATCH_ELEMS = 4


class FakePrompt:
    """Stand-in for ``voxcpm_audiocpp.Prompt``, recording what it continues from."""

    def __init__(
        self, has_reference: bool, prompt_text: str = "", features: np.ndarray | None = None
    ) -> None:
        self.has_reference = has_reference
        self.prompt_text = prompt_text
        self.features = features
        self.parent: FakePrompt | None = None

    @property
    def prompt_patches(self) -> int:
        return 0 if self.features is None else len(self.features)

    def continued(self, prompt_text: str, features: np.ndarray) -> FakePrompt:
        child = FakePrompt(self.has_reference, prompt_text, np.array(features))
        child.parent = self
        return child


class FakeNativeModel:
    """Stand-in for ``voxcpm_audiocpp.Model``: ``pieces`` audio pieces and latent patches per call."""

    sample_rate = SAMPLE_RATE
    encoder_sample_rate = ENCODER_RATE
    info: dict[str, Any] = {"backend": "fake", "gpu_name": "none", "sample_rate": SAMPLE_RATE}

    def __init__(self, seconds: float = 3.0, pieces: int = 3) -> None:
        self.seconds = seconds
        self.pieces = pieces
        self.encoded: list[tuple[np.ndarray | None, np.ndarray | None, str]] = []
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def encode_prompt(
        self, reference_audio: np.ndarray | None, prompt_audio: np.ndarray | None, prompt_text: str
    ) -> FakePrompt:
        self.encoded.append((reference_audio, prompt_audio, prompt_text))
        return FakePrompt(has_reference=reference_audio is not None)

    def generate(
        self,
        text: str,
        prompt: FakePrompt | None,
        steps: int,
        cfg: float,
        seed: int,
        min_tokens: int,
        max_tokens: int,
        on_audio: Callable[[np.ndarray], bool],
    ) -> np.ndarray:
        call = len(self.calls)
        self.calls.append({"text": text, "prompt": prompt, "steps": steps, "cfg": cfg, "seed": seed})
        if self.error is not None:
            raise self.error
        piece = np.zeros(int(self.seconds * SAMPLE_RATE / self.pieces), dtype=np.float32)
        produced = 0
        for _ in range(self.pieces):
            produced += 1
            if not on_audio(piece):
                break
        return np.full((produced, PATCH_ELEMS), float(call + 1), dtype=np.float32)


def _sine_wav(path: Path, rate: int = 24000, seconds: float = 1.0) -> Path:
    """Synthetic reference clip (a sine wave), never a real voice."""
    t = np.arange(int(rate * seconds), dtype=np.float32) / rate
    sf.write(path, 0.3 * np.sin(2 * np.pi * 220 * t), rate)
    return path


def test_prompt_cache_encodes_once_resampled_and_reuses(tmp_path: Path) -> None:
    model = FakeNativeModel()
    adapter = AudioCppAdapter(model)
    ref = _sine_wav(tmp_path / "ref.wav")

    first = adapter.get_or_build_prompt_cache("voice", reference_wav_path=ref)
    second = adapter.get_or_build_prompt_cache("voice", reference_wav_path=ref)

    assert first is second and first is not None and first["mode"] == "reference"
    assert len(model.encoded) == 1
    reference, prompt, _ = model.encoded[0]
    assert prompt is None and reference is not None
    assert reference.dtype == np.float32 and abs(len(reference) - ENCODER_RATE) <= 1


def test_prompt_cache_with_prompt_clip_is_continuation(tmp_path: Path) -> None:
    adapter = AudioCppAdapter(FakeNativeModel())
    cache = adapter.get_or_build_prompt_cache(
        "voice", prompt_wav_path=_sine_wav(tmp_path / "p.wav"), prompt_text="hello"
    )
    assert cache is not None and cache["mode"] == "continuation"


def test_prompt_cache_unreadable_clip_returns_none(tmp_path: Path) -> None:
    adapter = AudioCppAdapter(FakeNativeModel())
    assert adapter.get_or_build_prompt_cache("voice", reference_wav_path=tmp_path / "missing.wav") is None
    assert adapter.get_or_build_prompt_cache("voice") is None


def test_chain_cache_continues_reference_prompts_only() -> None:
    base = FakePrompt(has_reference=True)
    feats = [np.ones(PATCH_ELEMS), np.full(PATCH_ELEMS, 2.0)]

    chained = AudioCppAdapter.chain_cache({"mode": "reference", "prompt": base}, "anchor text ", feats)

    assert chained is not None and chained["mode"] == "ref_continuation"
    assert chained["prompt"].parent is base
    assert chained["prompt"].prompt_text == "anchor text "
    assert chained["prompt"].features.shape == (2, PATCH_ELEMS)
    assert AudioCppAdapter.chain_cache({"mode": "continuation", "prompt": base}, "t", feats) is None
    assert AudioCppAdapter.chain_cache({"mode": "reference", "prompt": base}, "t", []) is None


def test_generate_block_streams_audio_and_collects_latents() -> None:
    model = FakeNativeModel(seconds=1.5, pieces=3)
    adapter = AudioCppAdapter(model)
    feats: list[Any] = []

    pieces = list(adapter.generate_block("hi", collect_feats=feats, cfg_value=1.5, inference_timesteps=7))

    assert len(pieces) == 3 and all(p.dtype == np.float32 for p in pieces)
    assert sum(len(p) for p in pieces) == int(1.5 * SAMPLE_RATE)
    assert len(feats) == 3 and feats[0].shape == (PATCH_ELEMS,)
    assert model.calls[0]["cfg"] == 1.5 and model.calls[0]["steps"] == 7
    assert not adapter.lock.locked()


def test_generate_block_closed_early_stops_native_generation() -> None:
    model = FakeNativeModel(pieces=50)
    adapter = AudioCppAdapter(model)

    gen = adapter.generate_block("hi")
    next(gen)
    gen.close()

    assert not adapter.lock.locked()
    assert len(model.calls) == 1


def test_generate_block_cancelled_yields_nothing_more() -> None:
    cancel = threading.Event()
    adapter = AudioCppAdapter(FakeNativeModel(pieces=50))

    received = 0
    for _ in adapter.generate_block("hi", cancel_event=cancel):
        received += 1
        cancel.set()

    assert received == 1 and not adapter.lock.locked()


def test_generate_block_native_error_reaches_caller() -> None:
    model = FakeNativeModel()
    model.error = RuntimeError("ggml failure")
    adapter = AudioCppAdapter(model)

    with pytest.raises(RuntimeError, match="ggml failure"):
        list(adapter.generate_block("hi"))
    assert not adapter.lock.locked()


def test_seed_is_per_thread_and_random_when_unset() -> None:
    model = FakeNativeModel(pieces=1)
    adapter = AudioCppAdapter(model)

    adapter.apply_seed(1234)
    list(adapter.generate_block("a"))
    worker = threading.Thread(target=lambda: list(adapter.generate_block("b")))
    worker.start()
    worker.join()

    assert model.calls[0]["seed"] == 1234
    assert 0 <= model.calls[1]["seed"] < 2**32


def _audiocpp_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: FakeNativeModel, chunks: list[Chunk]
) -> VoiceEngine:
    gguf = tmp_path / "voxcpm2.gguf"
    gguf.write_bytes(b"")
    settings = Settings(
        engine_backend="audiocpp",
        audiocpp_model_path=str(gguf),
        device="cuda",
        output_dir=tmp_path / "outputs",
        ui_enabled=False,
    )
    loads: list[tuple[str, str]] = []

    def fake_load(path: str, device: str, threads: int, max_prompt_seconds: float) -> FakeNativeModel:
        loads.append((path, device))
        return model

    monkeypatch.setattr("voice_engine.core.engine.load_native_model", fake_load)
    monkeypatch.setattr("voice_engine.core.engine.split_text", lambda *a, **k: chunks)
    engine = VoiceEngine.from_config(settings)
    engine.load_model()
    assert loads == [(str(gguf), "cuda")]
    return engine


def _blocks(count: int) -> list[Chunk]:
    """Blocks whose text estimates ~2.9 s, so a 3 s generation counts as healthy."""
    return [
        Chunk(text=f"Sentence {i} is long enough for a block.", style="calm", boundary_type="sentence")
        for i in range(count)
    ]


def test_engine_on_audiocpp_chains_blocks_to_the_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeNativeModel(seconds=3.0, pieces=3)
    engine = _audiocpp_engine(tmp_path, monkeypatch, model, _blocks(3))
    ref = _sine_wav(tmp_path / "ref.wav")

    audio = engine.synthesize("x", language="en", reference_wav=ref, voice_id="v", seed=7)

    assert engine.backend == "audiocpp" and engine.runtime_info["engine"] == "audio.cpp"
    assert len(audio) > 0 and len(model.calls) == 3
    anchor_prompt = model.calls[0]["prompt"]
    assert anchor_prompt.parent is None and model.calls[0]["text"].startswith("(calm)")
    for call in model.calls[1:]:
        assert call["prompt"].parent is anchor_prompt
        assert call["prompt"].prompt_text == "(calm)Sentence 0 is long enough for a block. "
        np.testing.assert_array_equal(call["prompt"].features, np.full((3, PATCH_ELEMS), 1.0))
        assert not call["text"].startswith("(")
    assert {call["seed"] for call in model.calls} == {7}


def test_engine_on_audiocpp_streaming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = FakeNativeModel(seconds=3.0, pieces=3)
    engine = _audiocpp_engine(tmp_path, monkeypatch, model, _blocks(2))

    pieces = list(
        engine.synthesize_streaming("x", language="en", reference_wav=_sine_wav(tmp_path / "r.wav"))
    )

    assert pieces and len(model.calls) == 2
    assert model.calls[1]["prompt"].parent is model.calls[0]["prompt"]


def test_engine_on_audiocpp_missing_gguf_without_download_fails(tmp_path: Path) -> None:
    settings = Settings(
        engine_backend="audiocpp",
        audiocpp_model_path=str(tmp_path / "absent.gguf"),
        auto_download=False,
        ui_enabled=False,
    )
    with pytest.raises(ModelNotFoundError):
        VoiceEngine.from_config(settings).load_model()


def test_audiocpp_backend_never_imports_torch(tmp_path: Path) -> None:
    """The audio.cpp image ships without PyTorch, so the engine and serving layer must not import it."""
    script = f"""
import sys
import numpy as np
import voice_engine.serving
from voice_engine.core.config import Settings
from voice_engine.core.engine import VoiceEngine
from voice_engine.serving.gpu import GpuHealth, is_oom_error

engine = VoiceEngine.from_config(Settings(engine_backend="audiocpp", device="auto",
                                          audiocpp_model_path={str(tmp_path / "m.gguf")!r}))
assert engine.backend == "audiocpp"
assert not is_oom_error(RuntimeError("bad"))
gpu = GpuHealth()
gpu.mark_oom()
gpu.recover()
assert gpu.needs_restart
assert "torch" not in sys.modules, "torch was imported"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
