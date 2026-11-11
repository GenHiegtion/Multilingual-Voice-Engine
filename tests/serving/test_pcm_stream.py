"""Tests for PCM16 conversion and the background PCM producer."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
import torch

from voice_engine.serving.pcm_stream import PcmProducer, encode_pcm16, to_pcm16_bytes


def test_to_pcm16_bytes_bytes_arrays_and_tensors_give_same_pcm() -> None:
    expected = np.array([0, 16383, -32767], dtype="<i2").tobytes()
    floats = [0.0, 0.5, -1.5]  # -1.5 is clipped to -1.0

    assert to_pcm16_bytes(b"\x01\x02") == b"\x01\x02"
    assert to_pcm16_bytes(np.array(floats, dtype=np.float32)) == expected
    assert to_pcm16_bytes(torch.tensor(floats)) == expected
    assert to_pcm16_bytes(np.array([1, -2], dtype=np.int16)) == np.array([1, -2], dtype="<i2").tobytes()


def test_encode_pcm16_bytes_returns_base64() -> None:
    assert encode_pcm16(b"\x01\x00") == "AQA="


def test_pcm_producer_backlog_is_joined_and_capped() -> None:
    producer = PcmProducer([b"aa", b"bb", b"cc"], max_batch_bytes=4)
    producer.start()
    producer.join()
    assert list(producer.batches()) == [b"aabb", b"cc"]


def test_pcm_producer_engine_failure_yields_queued_audio_then_raises() -> None:
    def chunks() -> Iterator[bytes]:
        yield b"\x01\x00"
        raise RuntimeError("engine broke")

    producer = PcmProducer(chunks())
    producer.start()
    producer.join()
    batches = producer.batches()
    assert next(batches) == b"\x01\x00"
    with pytest.raises(RuntimeError, match="engine broke"):
        next(batches)


def test_pcm_producer_join_before_start_returns_immediately() -> None:
    PcmProducer([]).join(timeout=0.1)
