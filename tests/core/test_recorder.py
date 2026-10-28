"""Unit tests for session recorder and file persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from voice_engine.core.recorder import (
    ensure_feature_dirs,
    make_session_id,
    save_generation_session,
)


def test_make_session_id():
    """Verify session ID has expected timestamp format."""
    sid = make_session_id()
    assert "_" in sid
    assert len(sid) >= 15


def test_ensure_feature_dirs(tmp_path: Path, monkeypatch):
    """Verify ensure_feature_dirs creates subdirectories."""
    fake_in = tmp_path / "in"
    fake_out = tmp_path / "out"
    monkeypatch.setattr("voice_engine.core.recorder.get_records_base_dirs", lambda: (fake_in, fake_out))

    in_dir, out_dir = ensure_feature_dirs("tts")
    assert in_dir.exists()
    assert out_dir.exists()
    assert in_dir.name == "tts"
    assert out_dir.name == "tts"


def test_save_generation_session(tmp_path: Path, monkeypatch):
    """Verify save_generation_session creates both wav and json metadata files."""
    fake_in = tmp_path / "in"
    fake_out = tmp_path / "out"
    monkeypatch.setattr("voice_engine.core.recorder.get_records_base_dirs", lambda: (fake_in, fake_out))

    audio = np.zeros(4800, dtype=np.float32)
    input_params = {"text": "Hello test", "language": "en"}
    metrics = {"total_time_seconds": 0.42}

    audio_path, json_path = save_generation_session(
        feature="tts",
        input_params=input_params,
        audio_data=audio,
        sample_rate=48000,
        metrics=metrics,
    )

    assert audio_path.exists()
    assert json_path.exists()

    # Verify audio file
    data, sr = sf.read(str(audio_path))
    assert sr == 48000
    assert len(data) == 4800

    # Verify JSON metadata
    with open(json_path, encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["feature"] == "tts"
    assert meta["inputs"]["text"] == "Hello test"
    assert meta["metrics"]["total_time_seconds"] == 0.42


def test_save_generation_session_disabled_when_record_sessions_false(tmp_path: Path, monkeypatch):
    """Verify save_generation_session does NOT create files when record_sessions is False."""
    from voice_engine.core.config import Settings

    fake_in = tmp_path / "in"
    fake_out = tmp_path / "out"
    monkeypatch.setattr("voice_engine.core.recorder.get_records_base_dirs", lambda: (fake_in, fake_out))
    monkeypatch.setattr(
        "voice_engine.core.recorder.get_settings",
        lambda: Settings(record_sessions=False),
    )

    audio = np.zeros(4800, dtype=np.float32)
    audio_path, json_path = save_generation_session(
        feature="tts",
        input_params={"text": "No record"},
        audio_data=audio,
    )

    assert audio_path is None
    assert json_path is None
    assert not fake_out.exists()
    assert not fake_in.exists()
