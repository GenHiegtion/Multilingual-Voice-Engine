"""Local test harness for Runpod Serverless handler.

Supports:
- --mock: Fast protocol & edge-case test using mock sine-wave engine (no GPU needed).
- --real: End-to-end integration test using real VoiceEngine on local MPS/CPU.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import io
import logging
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

# Add project root and src/ to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("test_local")


def generate_dummy_wav_base64(duration_sec: float = 2.0, sr: int = 48000) -> str:
    """Generate a dummy WAV audio file encoded in Base64 for testing."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    # 440 Hz sine wave
    sine = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, sine, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_mock_tests() -> None:
    """Run comprehensive mock protocol and validation tests."""
    logger.info("==================================================")
    logger.info("Running Mock Protocol & Edge Cases Test Suite")
    logger.info("==================================================")

    import src.runpod_handler as rh

    # 1. Setup mock engine
    mock_engine = MagicMock()
    mock_engine.sample_rate = 48000
    mock_engine.last_metrics = {
        "total_time_seconds": 0.1,
        "real_time_factor": 0.05,
    }

    # Synthesize streaming returns 2 chunks of float32 array
    chunk_1 = np.ones((2400,), dtype=np.float32) * 0.2
    chunk_2 = np.ones((2400,), dtype=np.float32) * -0.2

    def mock_synthesize_streaming(**kwargs: Any):
        yield chunk_1
        yield chunk_2

    mock_engine.synthesize_streaming.side_effect = mock_synthesize_streaming

    def mock_synthesize(**kwargs: Any):
        return np.ones((4800,), dtype=np.float32) * 0.1

    mock_engine.synthesize.side_effect = mock_synthesize

    rh.engine = mock_engine

    sample_b64 = generate_dummy_wav_base64(duration_sec=2.0)

    # Test 1: Standard streaming clone request
    logger.info("Test 1: Standard Streaming Clone...")
    job = {
        "input": {
            "text": "Hello, this is a streaming Voice Cloning test.",
            "ref_audio_base64": sample_b64,
            "stream": True,
            "prompt_text": "Sample reference voice",
        }
    }
    chunks = list(rh.handler(job))
    assert len(chunks) == 4, f"Expected 4 chunks (meta, audio, audio, done), got {len(chunks)}"
    assert chunks[0]["type"] == "meta" and chunks[0]["sample_rate"] == 48000
    assert chunks[1]["type"] == "audio" and chunks[1]["index"] == 0
    assert chunks[2]["type"] == "audio" and chunks[2]["index"] == 1
    assert chunks[3]["type"] == "done" and chunks[3]["total_chunks"] == 2
    logger.info("-> Test 1 PASSED!")

    # Test 2: Standard batch clone request
    logger.info("Test 2: Standard Batch Clone...")
    job_batch = {
        "input": {
            "text": "Batch mode test.",
            "ref_audio_base64": sample_b64,
            "stream": False,
            "speed": 1.0,
        }
    }
    batch_result = list(rh.handler(job_batch))
    assert len(batch_result) == 1, "Batch should yield single dict"
    res = batch_result[0]
    assert res["status"] == "success"
    assert "audio_base64" in res
    assert res["sample_rate"] == 48000
    logger.info("-> Test 2 PASSED!")

    # Test 3: Cache Hit on 2nd invocation with same voice
    logger.info("Test 3: Cache Hit verification...")
    initial_cache_len = len(rh._ref_cache)
    list(rh.handler(job))
    assert len(rh._ref_cache) == initial_cache_len, "Cache length should remain stable on hit"
    logger.info("-> Test 3 PASSED!")

    # Test 4: Different prompt_text produces different cache key
    logger.info("Test 4: Cache key differentiation by prompt_text...")
    k1 = rh.make_cache_key(sample_b64, "Transcript A")
    k2 = rh.make_cache_key(sample_b64, "Transcript B")
    assert k1 != k2, f"Keys must differ: {k1} vs {k2}"
    logger.info("-> Test 4 PASSED!")

    # Test 5: Rejection of banned parameter 'action'
    logger.info("Test 5: Rejection of banned parameter 'action'...")
    try:
        list(rh.handler({"input": {"text": "A", "ref_audio_base64": sample_b64, "action": "clone"}}))
        raise AssertionError("Failed to reject 'action'")
    except rh.WorkerError as err:
        assert err.code == "INVALID_PARAM"
        logger.info("-> Test 5 PASSED (Properly rejected 'action')")

    # Test 6: Rejection of banned parameter 'voice_description'
    logger.info("Test 6: Rejection of banned parameter 'voice_description'...")
    try:
        list(
            rh.handler(
                {
                    "input": {
                        "text": "A",
                        "ref_audio_base64": sample_b64,
                        "voice_description": "warm voice",
                    }
                }
            )
        )
        raise AssertionError("Failed to reject 'voice_description'")
    except rh.WorkerError as err:
        assert err.code == "INVALID_PARAM"
        logger.info("-> Test 6 PASSED (Properly rejected 'voice_description')")

    # Test 7: Rejection of banned parameter 'ref_audio_url'
    logger.info("Test 7: Rejection of banned parameter 'ref_audio_url'...")
    try:
        list(
            rh.handler(
                {
                    "input": {
                        "text": "A",
                        "ref_audio_base64": sample_b64,
                        "ref_audio_url": "https://example.com/a.wav",
                    }
                }
            )
        )
        raise AssertionError("Failed to reject 'ref_audio_url'")
    except rh.WorkerError as err:
        assert err.code == "INVALID_PARAM"
        logger.info("-> Test 7 PASSED (Properly rejected 'ref_audio_url')")

    # Test 8: Rejection of empty text
    logger.info("Test 8: Rejection of empty text...")
    try:
        list(rh.handler({"input": {"text": "   ", "ref_audio_base64": sample_b64}}))
        raise AssertionError("Failed to reject empty text")
    except rh.WorkerError as err:
        assert err.code == "INVALID_PARAM"
        logger.info("-> Test 8 PASSED (Properly rejected empty text)")

    # Test 9: Rejection of string stream="false"
    logger.info("Test 9: Rejection of stream='false' string...")
    try:
        list(rh.handler({"input": {"text": "A", "ref_audio_base64": sample_b64, "stream": "false"}}))
        raise AssertionError("Failed to reject string stream")
    except rh.WorkerError as err:
        assert err.code == "INVALID_PARAM"
        logger.info("-> Test 9 PASSED (Properly rejected string stream)")

    # Test 10: Rejection of speed != 1.0 when stream=true
    logger.info("Test 10: Rejection of speed != 1.0 in streaming...")
    try:
        list(
            rh.handler(
                {
                    "input": {
                        "text": "A",
                        "ref_audio_base64": sample_b64,
                        "stream": True,
                        "speed": 1.2,
                    }
                }
            )
        )
        raise AssertionError("Failed to reject speed modifier during stream")
    except rh.WorkerError as err:
        assert err.code == "INVALID_PARAM"
        logger.info("-> Test 10 PASSED (Properly rejected speed when stream=true)")

    # Test 11: Rejection of batch text > 500 chars
    logger.info("Test 11: Rejection of batch text > 500 chars...")
    long_text = "A" * 501
    try:
        list(rh.handler({"input": {"text": long_text, "ref_audio_base64": sample_b64, "stream": False}}))
        raise AssertionError("Failed to reject long batch text")
    except rh.WorkerError as err:
        assert err.code == "TEXT_TOO_LONG_FOR_BATCH"
        logger.info("-> Test 11 PASSED (Properly rejected long batch text)")

    # Test 12: OOM handling and cleanup simulation
    logger.info("Test 12: Simulated OOM recovery flow...")
    import torch

    def oom_synthesize_streaming(**kwargs: Any):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory in test")

    mock_engine.synthesize_streaming.side_effect = oom_synthesize_streaming
    try:
        list(rh.handler(job))
        raise AssertionError("Failed to raise OOM")
    except rh.WorkerError as err:
        assert err.code == "CUDA_OOM"
        assert rh._pending_oom_cleanup is True
        logger.info("-> Test 12 PASSED (OOM caught and pending cleanup flag set)")

    # Test 13: Next request clears pending OOM cleanup
    logger.info("Test 13: Verifying VRAM cleanup on subsequent request...")
    mock_engine.synthesize_streaming.side_effect = mock_synthesize_streaming
    list(rh.handler(job))
    assert rh._pending_oom_cleanup is False
    logger.info("-> Test 13 PASSED (Pending OOM cleanup executed successfully)")

    # Test 14: Worker restart execution via patch
    logger.info("Test 14: Verifying os._exit execution when _needs_restart=True...")
    with patch("os._exit") as mock_exit:
        rh._needs_restart = True
        with contextlib.suppress(Exception):
            list(rh.handler(job))
        mock_exit.assert_called_once_with(1)
        rh._needs_restart = False
    logger.info("-> Test 14 PASSED (_needs_restart triggers os._exit(1))")

    logger.info("==================================================")
    logger.info("ALL 14 MOCK PROTOCOL TESTS PASSED CLEANLY! 🎉")
    logger.info("==================================================")


def run_real_tests() -> None:
    """Run real VoiceEngine synthesis test on local hardware."""
    logger.info("==================================================")
    logger.info("Running Real VoiceEngine Integration Test")
    logger.info("==================================================")

    import src.runpod_handler as rh

    sample_b64 = generate_dummy_wav_base64(duration_sec=2.0)
    job = {
        "input": {
            "text": "Testing real voice synthesis on local device.",
            "ref_audio_base64": sample_b64,
            "stream": True,
            "timesteps": 5,
        }
    }

    start = time.perf_counter()
    chunks = list(rh.handler(job))
    elapsed = time.perf_counter() - start
    logger.info("Synthesis finished in %.2fs. Total chunks yielded: %d", elapsed, len(chunks))
    for c in chunks:
        if c.get("type") == "meta":
            logger.info("Meta: %s", c)
        elif c.get("type") == "done":
            logger.info("Done: %s", c)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Runpod Serverless Handler locally")
    parser.add_argument("--mock", action="store_true", help="Run fast mock protocol & validation tests")
    parser.add_argument("--real", action="store_true", help="Run real end-to-end inference")
    args = parser.parse_args()

    if args.real:
        run_real_tests()
    else:
        run_mock_tests()
