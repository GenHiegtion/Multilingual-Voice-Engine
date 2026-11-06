"""Unit tests for Voice-Engine core, device resolution, and configuration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voice_engine.core.config import (
    SUPPORTED_LANGUAGES,
    Settings,
    normalize_language,
    resolve_model_path,
    validate_language,
)
from voice_engine.core.device import (
    MPSRuntimeError,
    resolve_device,
    resolve_optimize,
    safe_inference,
)
from voice_engine.core.engine import VoiceEngine
from voice_engine.core.exceptions import AudioTooLongError, UnsupportedLanguageError


def test_resolve_device_priority():
    """Verify resolve_device respects device overrides and priority."""
    assert resolve_device("cpu") == "cpu"
    auto_dev = resolve_device("auto")
    assert auto_dev in {"mps", "cuda", "cpu"}


def test_resolve_optimize_safety():
    """Verify torch.compile is disabled on MPS/CPU and only enabled on CUDA."""
    assert resolve_optimize("mps") is False
    assert resolve_optimize("cpu") is False
    assert resolve_optimize("cuda") is True
    assert resolve_optimize("cuda:0") is True


def test_safe_inference_mps_error():
    """Verify safe_inference catches MPS RuntimeError and wraps into MPSRuntimeError (fail-fast)."""

    def _fail_mps():
        raise RuntimeError("MPS backend out of memory or unsupported op in mps graph")

    with pytest.raises(MPSRuntimeError) as excinfo:
        safe_inference(_fail_mps, primary_device="mps")
    assert "MPS runtime error" in str(excinfo.value)


def test_safe_inference_other_error():
    """Verify safe_inference re-raises standard errors when not MPS-related."""

    def _fail_value():
        raise ValueError("Invalid argument")

    with pytest.raises(ValueError):
        safe_inference(_fail_value, primary_device="mps")


def test_language_normalization_and_validation():
    """Verify supported languages normalization and validation."""
    assert normalize_language("vi") == "vi"
    assert normalize_language(" VI ") == "vi"
    assert normalize_language(" EN ") == "en"
    assert normalize_language(" AUTO ") == "auto"

    # 'auto' mode must be valid
    assert validate_language("auto") == "auto"
    assert validate_language(" AUTO ") == "auto"

    # All 8 languages must be valid
    for lang in SUPPORTED_LANGUAGES:
        assert validate_language(lang) == lang
        assert validate_language(lang.upper()) == lang

    # Unsupported language must raise UnsupportedLanguageError
    with pytest.raises(UnsupportedLanguageError) as excinfo:
        validate_language("de")
    assert "Unsupported language: 'de'" in str(excinfo.value)


def test_text_formatting_voice_design():
    """Verify format_text_with_description adds (desc) prefix correctly."""
    assert VoiceEngine.format_text_with_description("Hello") == "Hello"
    assert VoiceEngine.format_text_with_description("Hello", "cheerful female") == "(cheerful female)Hello"
    # If description already wrapped in parentheses
    assert VoiceEngine.format_text_with_description("Hello", "(cheerful female)") == "(cheerful female)Hello"


def test_audio_too_long_validation(test_settings: Settings):
    """Verify text exceeding max duration raises AudioTooLongError."""
    # test_settings has max_audio_seconds=30
    engine = VoiceEngine.from_config(test_settings)
    # ~12 chars/sec -> 30s * 12 = 360 chars max. 1000 chars should raise AudioTooLongError
    long_text = "word " * 200
    with pytest.raises(AudioTooLongError):
        engine._validate_length(long_text)


def test_synthesize(test_engine: VoiceEngine):
    """Verify synthesize produces a 1D numpy array."""
    audio = test_engine.synthesize(text="Testing synthesis", language="en")
    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1
    assert len(audio) > 0


def test_synthesize_speed(test_engine: VoiceEngine):
    """Verify synthesize with speed modifier adjusts audio duration appropriately."""
    audio_normal, metrics_normal = test_engine.synthesize(
        text="Testing speed", language="en", speed=1.0, return_metrics=True
    )
    audio_fast, metrics_fast = test_engine.synthesize(
        text="Testing speed", language="en", speed=1.5, return_metrics=True
    )
    audio_slow, metrics_slow = test_engine.synthesize(
        text="Testing speed", language="en", speed=0.5, return_metrics=True
    )

    assert len(audio_fast) < len(audio_normal)
    assert len(audio_slow) > len(audio_normal)
    assert metrics_fast["speed"] == 1.5
    assert metrics_slow["speed"] == 0.5


def test_synthesize_streaming(test_engine: VoiceEngine):
    """Verify synthesize_streaming yields raw PCM bytes."""
    chunks = list(test_engine.synthesize_streaming(text="Testing stream", language="en"))
    assert len(chunks) > 0
    total_bytes = b"".join(chunks)
    # Raw int16 PCM bytes must be a multiple of 2 (16 bits = 2 bytes per sample)
    assert len(total_bytes) % 2 == 0


def test_save_audio(test_engine: VoiceEngine, tmp_path: Path):
    """Verify save_audio correctly writes audio to disk."""
    audio = test_engine.synthesize(text="Hello", language="vi")
    out_file = tmp_path / "test.wav"
    saved = test_engine.save_audio(audio, out_file)
    assert saved.exists()
    assert saved.stat().st_size > 44  # Valid WAV header is at least 44 bytes


def test_resolve_model_path(tmp_path: Path):
    """Verify resolve_model_path checks local files first."""
    # Existing directory
    test_dir = tmp_path / "CustomVox"
    test_dir.mkdir()
    assert resolve_model_path(test_dir) == str(test_dir)

    # Remote fallback
    assert resolve_model_path("openbmb/VoxCPM2") in {
        "models/voxcpm",
        "models/VoxCPM2",
        "openbmb/VoxCPM2",
    }


def test_settings_unprefixed_env_vars(monkeypatch: pytest.MonkeyPatch):
    """Verify Settings loads unprefixed environment variables (e.g. MODEL_NAME, DEVICE)."""
    monkeypatch.setenv("MODEL_NAME", "custom/model")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("RECORD_SESSIONS", "false")
    monkeypatch.setenv("REQUEST_TIMEOUT", "60.0")

    settings = Settings()
    assert settings.model_name == "custom/model"
    assert settings.device == "cpu"
    assert settings.record_sessions is False
    assert settings.request_timeout == 60.0


def test_setup_logging():
    """Verify setup_logging configures root and voice_engine loggers without error."""
    import logging

    from voice_engine.core.logging import setup_logging

    setup_logging(level="DEBUG")
    logger = logging.getLogger("voice_engine.test")
    assert logger.getEffectiveLevel() <= logging.INFO


def test_save_generation_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify save_generation_session stores both .wav and .json properly."""
    import json

    from voice_engine.core.recorder import save_generation_session

    fake_inputs_base = tmp_path / "inputs"
    fake_outputs_base = tmp_path / "outputs"
    monkeypatch.setattr(
        "voice_engine.core.recorder.get_records_base_dirs",
        lambda: (fake_inputs_base, fake_outputs_base),
    )

    audio = np.zeros(24000, dtype=np.float32)
    input_params = {"text": "Unit test prompt", "language": "en"}
    metrics = {"total_time_seconds": 1.25, "time_to_first_chunk_seconds": 0.45}

    wav_path, json_path = save_generation_session(
        feature="tts",
        input_params=input_params,
        audio_data=audio,
        sample_rate=24000,
        metrics=metrics,
    )

    assert wav_path.exists()
    assert json_path.exists()
    assert wav_path.name.endswith(".wav")
    assert json_path.name.endswith(".json")

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    assert data["feature"] == "tts"
    assert data["inputs"]["text"] == "Unit test prompt"
    assert data["metrics"]["total_time_seconds"] == 1.25
    assert data["metrics"]["time_to_first_chunk_seconds"] == 0.45


def test_voice_engine_warmup(test_engine: VoiceEngine):
    """Verify warmup runs without raising exceptions."""
    test_engine.warmup()
    assert hasattr(test_engine, "last_metrics")
    assert "total_time_seconds" in test_engine.last_metrics


def test_clone_mode_controllable_vs_hifi(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Verify CONTROLLABLE prefixes (style) while HIFI omits style but retains tags."""
    called_texts: list[str] = []

    def mock_generate_block(text: str, **kwargs):
        called_texts.append(text)
        yield np.zeros(2400, dtype=np.float32)

    monkeypatch.setattr(test_engine.adapter, "generate_block", mock_generate_block)

    # 1. Controllable mode
    test_engine.synthesize(
        text="(cheerful) Xin chào bạn [laughing]!",
        clone_mode="controllable",
        language="vi",
    )
    assert any("(cheerful)" in t and "[laughing]" in t for t in called_texts)

    called_texts.clear()

    # 2. Hifi mode
    test_engine.synthesize(
        text="(cheerful) Xin chào bạn [laughing]!",
        clone_mode="hifi",
        language="vi",
    )
    assert any("[laughing]" in t and "(cheerful)" not in t for t in called_texts)


def test_generator_exit_stops_subsequent_blocks(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Closing the stream during block 1 ensures block 2 is never generated."""
    called_blocks: list[str] = []

    def mock_generate_block(text: str, **kwargs):
        called_blocks.append(text)
        for _ in range(5):
            yield 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 0.1, 4800, dtype=np.float32))

    monkeypatch.setattr(test_engine.adapter, "generate_block", mock_generate_block)

    text = "Câu thứ nhất rất dài và hoàn chỉnh. Câu thứ hai tiếp nối ngay sau đó."
    stream = test_engine.synthesize_streaming(text=text, language="vi")

    # Read 1 chunk then close
    chunk = next(stream)
    assert len(chunk) > 0
    stream.close()

    assert len(called_blocks) == 1, "Block 2 should never be requested after generator.close()"


def test_cancel_event_streaming(test_engine: VoiceEngine):
    """Setting cancel_event stops streaming synthesis cleanly."""
    import threading

    cancel_event = threading.Event()
    cancel_event.set()

    chunks = list(
        test_engine.synthesize_streaming(
            text="Hôm nay trời rất đẹp. Tôi đi dạo quanh hồ.",
            language="vi",
            cancel_event=cancel_event,
        )
    )
    assert len(chunks) == 0


def test_seed_sets_torch_manual_seed(test_engine: VoiceEngine):
    """Verify passing seed sets PyTorch RNG state deterministically."""
    import torch

    test_engine.synthesize("Hello deterministic", language="en", seed=12345)
    state1 = torch.get_rng_state()

    test_engine.synthesize("Hello deterministic", language="en", seed=12345)
    state2 = torch.get_rng_state()

    assert torch.equal(state1, state2)


def test_resolve_device_priority_order(monkeypatch: pytest.MonkeyPatch):
    """Verify priority: CUDA -> MPS -> CPU."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    assert resolve_device("auto") == "cuda"

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    assert resolve_device("auto") == "mps"

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)
    assert resolve_device("auto") == "cpu"


class _FakeTTSModel:
    """Fake VoxCPM ``tts_model`` recording every prompt cache and RNG state it receives."""

    def __init__(self, sample_rate: int, patches: int = 3) -> None:
        self.sample_rate = sample_rate
        self.patches = patches
        self.caches: list[dict] = []
        self.texts: list[str] = []
        self.rng_values: list[float] = []

    def build_prompt_cache(self, prompt_text=None, prompt_wav_path=None, reference_wav_path=None):
        import torch

        return {"ref_audio_feat": torch.zeros(2, 2, 3), "mode": "reference"}

    def _generate_with_prompt_cache(self, target_text, prompt_cache, **kwargs):
        import torch

        self.caches.append(prompt_cache)
        self.texts.append(target_text)
        self.rng_values.append(float(torch.rand(1)))
        seq: list = []
        for i in range(self.patches):
            seq.append(torch.full((1, 1, 2, 3), float(i + 1)))
            audio = np.zeros((1, self.sample_rate // self.patches + 1), dtype=np.float32)
            yield (audio, None, list(seq))


def _chain_engine(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch, chunks: list) -> _FakeTTSModel:
    fake = _FakeTTSModel(test_engine.sample_rate)
    test_engine._voxcpm.tts_model = fake
    test_engine._adapter = None
    monkeypatch.setattr("voice_engine.core.engine.split_text", lambda *a, **k: chunks)
    return fake


def _blocks(*styles: str | None) -> list:
    from voice_engine.core.text import Chunk

    return [Chunk(text=f"Sentence {i}.", style=s, boundary_type="sentence") for i, s in enumerate(styles)]


def test_clone_chains_previous_block_context(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Blocks after the first continue from only the single previous block, keeping the reference."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks("calm", "calm", "calm"))
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v")

    assert fake.caches[0]["mode"] == "reference"
    for cache in fake.caches[1:]:
        assert cache["mode"] == "ref_continuation"
        assert cache["ref_audio_feat"] is fake.caches[0]["ref_audio_feat"]
        assert cache["audio_feat"].shape == (fake.patches, 2, 3)
    assert fake.caches[1]["prompt_text"] == "(calm)Sentence 0. "
    assert fake.caches[2]["prompt_text"] == "(calm)Sentence 1. "


def test_clone_chain_keeps_style_only_at_text_start(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
):
    """The (style) instruction must lead the text the model reads, never appear mid-text."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks("calm", "calm", "calm"))
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v")

    assert fake.texts == ["(calm)Sentence 0.", "Sentence 1.", "Sentence 2."]
    for cache, target in zip(fake.caches, fake.texts, strict=True):
        full = cache.get("prompt_text", "") + target
        assert full.startswith("(calm)")
        assert full.count("(") == 1


def test_clone_chain_preserves_vocalization_tags(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """[tag] markers stay in the continuation text so it matches the audio that contains them."""
    from voice_engine.core.text import Chunk

    chunks = [
        Chunk(text="[laughing] Hello there.", style=None, boundary_type="sentence"),
        Chunk(text="Next one.", style=None, boundary_type="sentence"),
    ]
    fake = _chain_engine(test_engine, monkeypatch, chunks)
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v")
    assert fake.caches[1]["prompt_text"] == "[laughing] Hello there. "


def test_clone_chain_skips_runaway_previous_block(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """A previous block far longer than its text warrants is not used as context."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    monkeypatch.setattr("voice_engine.core.engine.estimate_sec", lambda text: 0.2)
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v")
    assert all(c["mode"] == "reference" for c in fake.caches)
    assert fake.texts == ["Sentence 0.", "Sentence 1."]


def test_clone_chain_disabled_uses_base_cache(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """chain_context=False keeps every block independent."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v", chain_context=False)
    assert all(c["mode"] == "reference" for c in fake.caches)


def test_clone_chain_breaks_on_style_change(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """A style change between blocks must not carry the previous block's context."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks("happy", "sad", "sad"))
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v")
    assert [c["mode"] for c in fake.caches] == ["reference", "reference", "ref_continuation"]


def test_clone_chain_skips_non_reference_cache(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Ultimate cloning (continuation cache) is left untouched."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    fake.build_prompt_cache = lambda **kw: {"audio_feat": None, "prompt_text": "p", "mode": "continuation"}
    test_engine.synthesize("x", language="en", prompt_wav="p.wav", prompt_text="p", voice_id="v")
    assert all(c["mode"] == "continuation" for c in fake.caches)


def test_clone_chain_skips_too_short_previous_block(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
):
    """A previous block shorter than the minimum is not used as context."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    fake.sample_rate = test_engine.sample_rate // 10  # blocks of ~0.1s
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v")
    assert all(c["mode"] == "reference" for c in fake.caches)


def test_clone_chain_streaming(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Streaming synthesis chains blocks the same way."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    list(test_engine.synthesize_streaming("x", language="en", reference_wav="ref.wav", voice_id="v"))
    assert [c["mode"] for c in fake.caches] == ["reference", "ref_continuation"]


def test_seed_reapplied_for_every_block(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Each block starts from the same RNG state when a seed is given."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None, None))
    test_engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v", seed=42)
    assert len(set(fake.rng_values)) == 1

    fake.rng_values.clear()
    list(
        test_engine.synthesize_streaming("x", language="en", reference_wav="ref.wav", voice_id="v2", seed=42)
    )
    assert len(set(fake.rng_values)) == 1


def test_streaming_publishes_delivery_metrics(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Streaming records pacing metrics and per-block chaining details in last_metrics."""
    _chain_engine(test_engine, monkeypatch, _blocks(None, None, None))
    test_engine.last_metrics = {}
    list(test_engine.synthesize_streaming("x", language="en", reference_wav="ref.wav", voice_id="v"))

    metrics = test_engine.last_metrics
    assert metrics["chain_context"] is True
    assert metrics["delivered_chunks"] > 0
    assert metrics["audio_duration_seconds"] > 0
    assert {"underrun_count", "min_prebuffer_seconds", "max_delivery_gap_seconds"} <= metrics.keys()
    assert [b["chained"] for b in metrics["blocks"]] == [False, True, True]
    assert all(b["audio_seconds"] > 0 for b in metrics["blocks"])
