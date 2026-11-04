"""Unit tests for VoxCPMAdapter and PromptCacheLRU."""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Generator

import numpy as np

from voice_engine.core.voxcpm_adapter import PromptCacheLRU, VoxCPMAdapter


class DummyVoxCPM:
    """Mock VoxCPM model producing predictable audio chunks."""

    def __init__(self, chunk_count: int = 3, chunk_len: int = 100) -> None:
        self.chunk_count = chunk_count
        self.chunk_len = chunk_len
        self.closed_generators: list[bool] = []
        self.call_count = 0

    def generate_streaming(self, text: str, **kwargs) -> Generator[np.ndarray, None, None]:
        self.call_count += 1
        closed_flag = False

        def _generator():
            nonlocal closed_flag
            try:
                for i in range(self.chunk_count):
                    yield np.full((self.chunk_len,), fill_value=float(i + 1), dtype=np.float32)
            finally:
                closed_flag = True
                self.closed_generators.append(True)

        gen = _generator()
        return gen


def test_prompt_cache_lru_capacity_and_order() -> None:
    """Test LRU eviction and access ordering."""
    cache = PromptCacheLRU(capacity=3)
    assert len(cache) == 0

    cache.put("v1", {"feat": 1})
    cache.put("v2", {"feat": 2})
    cache.put("v3", {"feat": 3})
    assert len(cache) == 3

    # Access v1 so it becomes most recently used
    assert cache.get("v1") == {"feat": 1}

    # Add v4 -> should evict v2 (since v1 was accessed, v2 became oldest)
    cache.put("v4", {"feat": 4})
    assert len(cache) == 3
    assert cache.get("v2") is None
    assert cache.get("v1") == {"feat": 1}
    assert cache.get("v3") == {"feat": 3}
    assert cache.get("v4") == {"feat": 4}

    cache.clear()
    assert len(cache) == 0


def test_lock_released_between_blocks() -> None:
    """Lock must be released between blocks so another request can acquire it."""
    mock_model = DummyVoxCPM(chunk_count=2)
    adapter = VoxCPMAdapter(mock_model)

    # Sequence: Request A runs block 1, Request B can acquire lock before A runs block 2
    b_acquired = threading.Event()
    b_done = threading.Event()

    def run_b():
        # Wait a tiny moment so A starts block 1
        time.sleep(0.01)
        for _ in adapter.generate_block("Request B block 1"):
            b_acquired.set()
        b_done.set()

    t_b = threading.Thread(target=run_b)
    t_b.start()

    # Block 1 of A
    for _ in adapter.generate_block("Request A block 1"):
        pass

    # A waits for B to acquire and complete before running block 2
    b_done.wait(timeout=2.0)
    assert b_acquired.is_set(), "Request B should have acquired lock between A's blocks"

    # Block 2 of A
    for _ in adapter.generate_block("Request A block 2"):
        pass

    t_b.join(timeout=2.0)
    assert mock_model.call_count == 3


def test_cancelled_while_waiting_for_lock() -> None:
    """Request waiting for lock exits immediately when cancel_event is set without calling model."""
    mock_model = DummyVoxCPM()
    adapter = VoxCPMAdapter(mock_model)

    # Acquire lock externally to simulate a busy GPU
    adapter.lock.acquire()
    cancel_event = threading.Event()
    executed = False

    def runner():
        nonlocal executed
        for _ in adapter.generate_block("Cancelled request", cancel_event=cancel_event):
            executed = True

    t = threading.Thread(target=runner)
    t.start()

    # Set cancel_event while runner is waiting for lock
    time.sleep(0.06)
    cancel_event.set()
    t.join(timeout=1.0)

    # Release external lock
    adapter.lock.release()

    assert not executed
    assert mock_model.call_count == 0, "Model should never be called if cancelled while waiting for lock"


def test_generator_close_releases_lock_immediately() -> None:
    """Closing the generator midway immediately releases the lock and closes inner generator."""
    mock_model = DummyVoxCPM(chunk_count=5)
    adapter = VoxCPMAdapter(mock_model)

    gen = adapter.generate_block("Partial stream")
    first_chunk = next(gen)
    assert isinstance(first_chunk, np.ndarray)

    # Lock must be held while reading
    assert adapter.lock.locked()

    # Close generator
    gen.close()

    # Lock must be immediately released
    assert not adapter.lock.locked(), "Lock should be released immediately upon generator.close()"
    assert len(mock_model.closed_generators) == 1, "Inner model generator should be closed explicitly"


def test_abandoned_generator_releases_lock_on_gc() -> None:
    """An abandoned generator releases lock once garbage collected."""
    mock_model = DummyVoxCPM(chunk_count=5)
    adapter = VoxCPMAdapter(mock_model)

    def consume_one():
        gen = adapter.generate_block("Abandoned stream")
        _ = next(gen)
        # Abandon gen without calling close() or reading remaining chunks

    consume_one()
    gc.collect()

    # Lock must be free
    assert not adapter.lock.locked(), "Lock must be released when generator is garbage collected"


def test_cancel_event_during_chunk_iteration() -> None:
    """Setting cancel_event mid-stream halts generation."""
    mock_model = DummyVoxCPM(chunk_count=10)
    adapter = VoxCPMAdapter(mock_model)
    cancel_event = threading.Event()

    yielded_chunks = []
    for chunk in adapter.generate_block("Stream to cancel", cancel_event=cancel_event):
        yielded_chunks.append(chunk)
        if len(yielded_chunks) == 2:
            cancel_event.set()

    assert len(yielded_chunks) == 2
    assert not adapter.lock.locked()


def test_generate_block_collects_latent_patches() -> None:
    """collect_feats receives the newest (patch, dim) latent of every step."""
    import torch

    class CacheModel:
        class tts_model:  # noqa: N801
            @staticmethod
            def _generate_with_prompt_cache(**kwargs):
                seq: list = []
                for i in range(3):
                    seq.append(torch.full((1, 1, 2, 4), float(i)))
                    yield (np.zeros((1, 10), dtype=np.float32), None, list(seq))

    adapter = VoxCPMAdapter(CacheModel())
    feats: list = []
    pieces = list(adapter.generate_block("t", prompt_cache={"mode": "reference"}, collect_feats=feats))

    assert len(pieces) == 3
    assert [f.shape for f in feats] == [(2, 4)] * 3
    assert [float(f[0, 0]) for f in feats] == [0.0, 1.0, 2.0]


def test_build_chained_cache() -> None:
    """Chained cache keeps the reference and uses only the previous block."""
    import torch

    from voice_engine.core.voxcpm_adapter import build_chained_cache

    base = {"ref_audio_feat": torch.zeros(2, 2, 4), "mode": "reference"}
    feats = [torch.ones(2, 4), torch.ones(2, 4)]
    cache = build_chained_cache(base, "Hello ", feats)

    assert cache is not None
    assert cache["mode"] == "ref_continuation"
    assert cache["prompt_text"] == "Hello "
    assert cache["audio_feat"].shape == (2, 2, 4)
    assert cache["ref_audio_feat"] is base["ref_audio_feat"]
    assert build_chained_cache({"mode": "continuation"}, "x", feats) is None
    assert build_chained_cache(base, "x", []) is None
