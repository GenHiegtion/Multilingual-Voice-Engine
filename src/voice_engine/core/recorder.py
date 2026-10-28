"""Session recorder for saving audio outputs and input metadata."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voice_engine.core.config import get_settings

log = logging.getLogger("voice_engine.core.recorder")

VALID_FEATURES = {"tts", "voice_design", "voice_clone", "ultimate_clone"}


def get_records_base_dirs() -> tuple[Path, Path]:
    """Retrieve base inputs/ and outputs/ directories from project root or settings."""
    cfg = get_settings()
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    inputs_dir = project_root / "inputs"
    outputs_dir = Path(cfg.output_dir) if cfg.output_dir else project_root / "outputs"
    if not outputs_dir.is_absolute():
        outputs_dir = project_root / outputs_dir
    return inputs_dir, outputs_dir


def ensure_feature_dirs(feature: str) -> tuple[Path, Path]:
    """Ensure subdirectories for the given feature exist in inputs/ and outputs/."""
    clean_feature = feature.strip().lower().replace("-", "_")
    feature_name = clean_feature if clean_feature in VALID_FEATURES else feature

    inputs_base, outputs_base = get_records_base_dirs()
    feature_inputs_dir = inputs_base / feature_name
    feature_outputs_dir = outputs_base / feature_name

    feature_inputs_dir.mkdir(parents=True, exist_ok=True)
    feature_outputs_dir.mkdir(parents=True, exist_ok=True)

    return feature_inputs_dir, feature_outputs_dir


def init_all_directories() -> None:
    """Pre-create all input and output subdirectories for all 4 features."""
    for feat in VALID_FEATURES:
        ensure_feature_dirs(feat)


def make_session_id() -> str:
    """Generate a unique timestamped session identifier."""
    now_str = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid.uuid4().hex[:6]
    return f"{now_str}_{short_uuid}"


def _make_json_serializable(obj: Any) -> Any:
    """Recursively convert objects to JSON-serializable types."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_make_json_serializable(item) for item in obj]
    return str(obj)


def save_generation_session(
    feature: str,
    input_params: dict[str, Any],
    audio_data: np.ndarray,
    sample_rate: int = 48000,
    metrics: dict[str, Any] | None = None,
) -> tuple[Path | None, Path | None]:
    """Save generated audio to outputs/<feature>/ and input metadata to inputs/<feature>/.

    Args:
        feature: One of 'tts', 'voice_design', 'voice_clone', 'ultimate_clone'.
        input_params: Dictionary of input parameters for this generation request.
        audio_data: Numpy audio array (float32 or int16).
        sample_rate: Audio sampling rate in Hz (default 48000).
        metrics: Optional runtime metrics (total_time_seconds, time_to_first_chunk_seconds, etc.).

    Returns:
        tuple[Path | None, Path | None]: (audio_output_path, input_metadata_path) or (None, None) if disabled.
    """
    cfg = get_settings()
    if not getattr(cfg, "record_sessions", True):
        log.debug("[%s] Session recording disabled by config (RECORD_SESSIONS=false).", feature)
        return None, None

    feature_inputs_dir, feature_outputs_dir = ensure_feature_dirs(feature)
    session_id = make_session_id()

    wav_filename = f"{session_id}.wav"
    json_filename = f"{session_id}.json"

    audio_path = feature_outputs_dir / wav_filename
    json_path = feature_inputs_dir / json_filename

    # 1. Save Audio File
    try:
        sf.write(str(audio_path), audio_data, sample_rate)
        log.info("[%s] Saved output audio to %s", feature, audio_path)
    except Exception as exc:
        log.error("[%s] Failed to save output audio to %s: %s", feature, audio_path, exc)
        raise

    # 2. Build metadata record
    audio_duration = float(len(audio_data) / max(sample_rate, 1))
    clean_metrics = dict(metrics or {})
    clean_metrics.setdefault("audio_duration_seconds", round(audio_duration, 3))
    clean_metrics.setdefault("sample_rate", sample_rate)

    metadata: dict[str, Any] = {
        "session_id": session_id,
        "feature": feature,
        "created_at": datetime.now(UTC).isoformat(),
        "inputs": _make_json_serializable(input_params),
        "metrics": _make_json_serializable(clean_metrics),
        "output_audio_file": str(audio_path.relative_to(audio_path.parent.parent.parent)),
    }

    # 3. Save JSON File
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        log.info("[%s] Saved input metadata to %s", feature, json_path)
    except Exception as exc:
        log.error("[%s] Failed to save input metadata to %s: %s", feature, json_path, exc)
        raise

    return audio_path, json_path
