"""Objective audio and streaming metrics used to compare variants.

These only flag likely problems (drift over time, runaway length, noise, playback stalls);
listening is still the final judgement.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np

from eval.backends.base import AudioArrival

WINDOW_SECONDS = 5.0
PATCH_SECONDS = 0.16  # one VoxCPM2 latent patch
_TAG_RE = re.compile(r"\[[^\]]*\]")
_STYLE_RE = re.compile(r"^\s*\([^)]*\)")


def spoken_chars(text: str) -> int:
    """Characters the model must speak: drops [tags], a leading (style) and extra whitespace."""
    lines = [_STYLE_RE.sub("", line) for line in text.splitlines()]
    plain = _TAG_RE.sub(" ", " ".join(lines))
    return len(" ".join(plain.split()))


def _db(x: float) -> float:
    return float(20 * np.log10(x + 1e-9))


def _thirds_drift(values: list[float]) -> float | None:
    """Mean of the last third minus mean of the first third, None when too short to tell."""
    if len(values) < 3:
        return None
    q = max(1, len(values) // 3)
    return round(float(np.mean(values[-q:]) - np.mean(values[:q])), 2)


def _window_stats(y: np.ndarray, sr: int) -> tuple[list[float], list[float]]:
    """Per-window loudness (dB, active samples only) and share of energy above 6 kHz (dB)."""
    n = int(WINDOW_SECONDS * sr)
    rms, hf = [], []
    for start in range(0, len(y) - n // 2, n):
        w = y[start : start + n]
        active = w[np.abs(w) > 1e-4]
        if len(active) < sr // 2:
            continue
        rms.append(_db(float(np.sqrt(np.mean(active**2)))))
        spec = np.abs(np.fft.rfft(w)) ** 2
        freqs = np.fft.rfftfreq(len(w), 1 / sr)
        hf.append(float(10 * np.log10(spec[freqs >= 6000].sum() / (spec.sum() + 1e-12) + 1e-12)))
    return rms, hf


def _noise_floor_db(y: np.ndarray, sr: int) -> float | None:
    """Median level of quiet-but-not-silent frames (pauses), in dBFS."""
    win, hop = int(0.03 * sr), int(0.01 * sr)
    if len(y) < win:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop]
    energy = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-9)
    quiet = (energy < np.percentile(energy, 95) - 30) & (energy > -80)
    return round(float(np.median(energy[quiet])), 1) if quiet.sum() > 10 else None


def _pitch_stats(y: np.ndarray, sr: int) -> dict[str, float | None]:
    """Median F0, drift of per-window median F0 and average in-window pitch range (semitones)."""
    import librosa

    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    hop = 256
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, _, _ = librosa.pyin(y16, fmin=70, fmax=900, sr=16000, frame_length=1024, hop_length=hop)
    voiced = f0[~np.isnan(f0)]
    if len(voiced) < 20:
        return {"f0_median_hz": None, "f0_window_sd_st": None, "f0_range_st": None}

    per_window = int(WINDOW_SECONDS * 16000 / hop)
    medians, ranges = [], []
    for start in range(0, len(f0), per_window):
        v = f0[start : start + per_window]
        v = v[~np.isnan(v)]
        if len(v) > 20:
            m = float(np.median(v))
            st = 12 * np.log2(v / m)
            medians.append(m)
            ranges.append(float(np.percentile(st, 95) - np.percentile(st, 5)))
    overall = float(np.median(voiced))
    window_sd = float(np.std(12 * np.log2(np.array(medians) / overall))) if len(medians) > 1 else None
    return {
        "f0_median_hz": round(overall, 1),
        "f0_window_sd_st": None if window_sd is None else round(window_sd, 2),
        "f0_range_st": round(float(np.mean(ranges)), 2) if ranges else None,
    }


def audio_metrics(y: np.ndarray, sr: int, text: str | None = None, pitch: bool = True) -> dict[str, Any]:
    """Whole-file metrics. Drift values compare the last third of 5 s windows with the first third."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    out: dict[str, Any] = {"duration_s": round(len(y) / sr, 2)}
    if len(y) == 0:
        return out

    out["peak"] = round(float(np.abs(y).max()), 3)
    out["clipped_samples"] = int((np.abs(y) >= 0.999).sum())
    rms, hf = _window_stats(y, sr)
    out["rms_drift_db"] = _thirds_drift(rms)
    out["rms_spread_db"] = round(max(rms) - min(rms), 2) if len(rms) > 1 else None
    out["hf_drift_db"] = _thirds_drift(hf)
    out["hf_spread_db"] = round(max(hf) - min(hf), 2) if len(hf) > 1 else None
    out["noise_floor_db"] = _noise_floor_db(y, sr)
    if pitch:
        out.update(_pitch_stats(y, sr))
    if text:
        chars = spoken_chars(text)
        if chars:
            out["patches_per_char"] = round(len(y) / sr / PATCH_SECONDS / chars, 3)
    return out


def stream_metrics(arrivals: list[AudioArrival]) -> dict[str, Any]:
    """Simulate playback that starts at the first chunk and report how often it would run dry."""
    if not arrivals:
        return {}
    first = arrivals[0]
    buffered_until = first.at_seconds + first.audio_seconds
    stalls, stall_seconds = 0, 0.0
    for a in arrivals[1:]:
        if a.at_seconds > buffered_until:
            stalls += 1
            stall_seconds += a.at_seconds - buffered_until
            buffered_until = a.at_seconds
        buffered_until += a.audio_seconds
    return {
        "first_audio_s": round(first.at_seconds, 3),
        "stalls": stalls,
        "stall_seconds": round(stall_seconds, 3),
    }


def block_metrics(server_metrics: dict[str, Any]) -> dict[str, Any]:
    """Summarize per-block details the engine reports in its done message, when present."""
    blocks = server_metrics.get("blocks") or []
    if not blocks:
        return {}
    seconds = [b.get("audio_seconds") or 0.0 for b in blocks]
    return {
        "blocks": len(blocks),
        "chained_blocks": sum(1 for b in blocks if b.get("chained")),
        "max_block_s": round(max(seconds), 2),
    }
