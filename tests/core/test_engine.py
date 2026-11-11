"""Unit tests for Voice-Engine core, device resolution, and configuration."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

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
from voice_engine.core.exceptions import AudioTooLongError, UnsupportedLanguageError, WarmupError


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


def test_warmup_synthesis_failure_raises_warmup_error(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_synthesize(**kwargs: Any) -> np.ndarray:
        raise RuntimeError("CUDA error: no kernel image is available")

    monkeypatch.setattr(test_engine, "synthesize", broken_synthesize)
    with pytest.raises(WarmupError, match="no kernel image") as exc_info:
        test_engine.warmup()
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_warmup_empty_audio_raises_warmup_error(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_engine, "synthesize", lambda **kwargs: np.empty((0,), dtype=np.float32))
    with pytest.raises(WarmupError, match="no audio"):
        test_engine.warmup()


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
    """Fake VoxCPM ``tts_model`` recording every prompt cache, text, cap and RNG state it receives.

    Each call yields ``patches`` pieces lasting ``durations[call]`` seconds in total (the last
    duration repeats). Calls listed in ``runaway_calls`` keep generating until ``max_len``.
    """

    def __init__(self, sample_rate: int, durations: tuple[float, ...] = (3.0,), patches: int = 3) -> None:
        self.sample_rate = sample_rate
        self.durations = durations
        self.patches = patches
        self.runaway_calls: set[int] = set()
        self.caches: list[dict] = []
        self.texts: list[str] = []
        self.max_lens: list[int | None] = []
        self.rng_values: list[float] = []

    def build_prompt_cache(self, prompt_text=None, prompt_wav_path=None, reference_wav_path=None):
        import torch

        return {"ref_audio_feat": torch.zeros(2, 2, 3), "mode": "reference"}

    def _generate_with_prompt_cache(self, target_text, prompt_cache, **kwargs):
        import torch

        call = len(self.caches)
        self.caches.append(prompt_cache)
        self.texts.append(target_text)
        self.max_lens.append(kwargs.get("max_len"))
        self.rng_values.append(float(torch.rand(1)))
        if call in self.runaway_calls:
            count, piece = kwargs["max_len"], int(0.16 * self.sample_rate)
        else:
            seconds = self.durations[min(call, len(self.durations) - 1)]
            count, piece = self.patches, int(seconds * self.sample_rate / self.patches)
        seq: list = []
        for i in range(count):
            seq.append(torch.full((1, 1, 2, 3), float(i + 1)))
            yield (np.zeros((1, piece), dtype=np.float32), None, list(seq))


def _chain_engine(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch, chunks: list, **fake_kwargs
) -> _FakeTTSModel:
    fake = _FakeTTSModel(test_engine.sample_rate, **fake_kwargs)
    test_engine._voxcpm.tts_model = fake
    test_engine._adapter = None
    monkeypatch.setattr("voice_engine.core.engine.split_text", lambda *a, **k: chunks)
    return fake


def _blocks(*styles: str | None) -> list:
    """Blocks whose text estimates ~2.9 s, so a 3 s generation counts as healthy."""
    from voice_engine.core.text import Chunk

    return [
        Chunk(text=f"Sentence {i} is long enough for a block.", style=s, boundary_type="sentence")
        for i, s in enumerate(styles)
    ]


def _synth(engine: VoiceEngine, **kwargs) -> None:
    engine.synthesize("x", language="en", reference_wav="ref.wav", voice_id="v", **kwargs)


def test_clone_chains_every_block_to_the_anchor(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Default mode: every later block continues from the first block, not from its predecessor."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks("calm", "calm", "calm", "calm"))
    _synth(test_engine)

    assert fake.caches[0]["mode"] == "reference"
    for cache in fake.caches[1:]:
        assert cache["mode"] == "ref_continuation"
        assert cache["ref_audio_feat"] is fake.caches[0]["ref_audio_feat"]
        assert cache["audio_feat"].shape == (fake.patches, 2, 3)
        assert cache["prompt_text"] == "(calm)Sentence 0 is long enough for a block. "


def test_clone_chain_previous_mode_follows_the_block_before(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
):
    """chain_mode='previous' keeps the older behaviour of continuing from the block before."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None, None))
    _synth(test_engine, chain_mode="previous")
    assert fake.caches[1]["prompt_text"] == "Sentence 0 is long enough for a block. "
    assert fake.caches[2]["prompt_text"] == "Sentence 1 is long enough for a block. "


def test_clone_chain_mode_comes_from_settings(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None, None))
    monkeypatch.setattr(test_engine.config, "clone_chain_mode", "previous")
    _synth(test_engine)
    assert fake.caches[2]["prompt_text"].startswith("Sentence 1")


def test_clone_chain_keeps_style_only_at_text_start(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
):
    """The (style) instruction must lead the text the model reads, never appear mid-text."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks("calm", "calm", "calm"))
    _synth(test_engine)

    assert fake.texts[0].startswith("(calm)Sentence 0")
    assert all(not t.startswith("(") for t in fake.texts[1:])
    for cache, target in zip(fake.caches, fake.texts, strict=True):
        full = cache.get("prompt_text", "") + target
        assert full.startswith("(calm)")
        assert full.count("(") == 1


def test_clone_chain_preserves_vocalization_tags(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """[tag] markers stay in the continuation text so it matches the audio that contains them."""
    from voice_engine.core.text import Chunk

    chunks = [
        Chunk(text="[laughing] Hello there, this is the first block.", style=None, boundary_type="sentence"),
        Chunk(text="Next one.", style=None, boundary_type="sentence"),
    ]
    fake = _chain_engine(test_engine, monkeypatch, chunks)
    _synth(test_engine)
    assert fake.caches[1]["prompt_text"] == "[laughing] Hello there, this is the first block. "


def test_short_first_block_is_not_the_anchor(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """A block under ANCHOR_MIN_SECONDS is skipped; the first healthy block becomes the anchor."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None, None, None), durations=(1.0, 3.0))
    _synth(test_engine)
    assert [c["mode"] for c in fake.caches] == [
        "reference",
        "reference",
        "ref_continuation",
        "ref_continuation",
    ]
    assert all(c["prompt_text"].startswith("Sentence 1") for c in fake.caches[2:])


def test_runaway_block_is_never_the_anchor(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """A block far longer than its text warrants is not used as context."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None, None), durations=(5.0, 3.0))
    _synth(test_engine)
    assert [c["mode"] for c in fake.caches] == ["reference", "reference", "ref_continuation"]
    assert fake.caches[2]["prompt_text"].startswith("Sentence 1")


def test_generation_is_capped_and_capped_blocks_flagged(
    test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch
):
    """Every block gets a max_len from its text; a block that hits it is flagged and not chained to."""
    from voice_engine.core.engine import PATCH_SECONDS, RUNAWAY_DURATION_RATIO
    from voice_engine.core.text import estimate_sec

    chunks = _blocks(None, None, None)
    fake = _chain_engine(test_engine, monkeypatch, chunks)
    fake.runaway_calls = {0}
    list(test_engine.synthesize_streaming("x", language="en", reference_wav="ref.wav", voice_id="v"))

    expected_cap = math.ceil(estimate_sec(chunks[0].text) * RUNAWAY_DURATION_RATIO / PATCH_SECONDS)
    assert fake.max_lens == [expected_cap] * 3
    blocks = test_engine.last_metrics["blocks"]
    assert [b["capped"] for b in blocks] == [True, False, False]
    assert [b["chained"] for b in blocks] == [False, False, True]
    assert blocks[0]["text_chars"] == len(chunks[0].text)


def test_short_text_cap_has_a_floor(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    from voice_engine.core.engine import PATCH_SECONDS, RUNAWAY_MIN_SECONDS
    from voice_engine.core.text import Chunk

    fake = _chain_engine(test_engine, monkeypatch, [Chunk(text="Hi.", style=None, boundary_type="end")])
    _synth(test_engine)
    assert fake.max_lens == [math.ceil(RUNAWAY_MIN_SECONDS / PATCH_SECONDS)]


def test_clone_chain_disabled_uses_base_cache(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """chain_context=False keeps every block independent."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    _synth(test_engine, chain_context=False)
    assert all(c["mode"] == "reference" for c in fake.caches)


def test_clone_chain_uses_the_anchor_of_each_style(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Context never crosses styles; a style that returns reuses its own anchor."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks("happy", "sad", "sad", "happy"))
    _synth(test_engine)
    assert [c["mode"] for c in fake.caches] == [
        "reference",
        "reference",
        "ref_continuation",
        "ref_continuation",
    ]
    assert fake.caches[2]["prompt_text"].startswith("(sad)Sentence 1")
    assert fake.caches[3]["prompt_text"].startswith("(happy)Sentence 0")


def test_clone_chain_skips_non_reference_cache(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Ultimate cloning (continuation cache) is left untouched."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None))
    fake.build_prompt_cache = lambda **kw: {"audio_feat": None, "prompt_text": "p", "mode": "continuation"}
    test_engine.synthesize("x", language="en", prompt_wav="p.wav", prompt_text="p", voice_id="v")
    assert all(c["mode"] == "continuation" for c in fake.caches)


def test_clone_chain_streaming(test_engine: VoiceEngine, monkeypatch: pytest.MonkeyPatch):
    """Streaming synthesis chains blocks the same way."""
    fake = _chain_engine(test_engine, monkeypatch, _blocks(None, None, None))
    list(test_engine.synthesize_streaming("x", language="en", reference_wav="ref.wav", voice_id="v"))
    assert [c["mode"] for c in fake.caches] == ["reference", "ref_continuation", "ref_continuation"]
    assert fake.caches[2]["prompt_text"].startswith("Sentence 0")
    assert test_engine.last_metrics["chain_mode"] == "anchor"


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
