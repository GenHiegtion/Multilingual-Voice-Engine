"""PCM16 encoding and a background producer that keeps the engine running while chunks are sent."""

from __future__ import annotations

import base64
import queue
import sys
import threading
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np

# About 2.7 s of 48 kHz PCM16 per message, so one message stays small whatever the backlog
MAX_BATCH_BYTES = 256 * 1024
PRODUCER_JOIN_TIMEOUT_SECONDS = 10.0
_INT16_MAX = 32767

_STREAM_END = object()


def to_pcm16_bytes(chunk: Any) -> bytes:
    """Convert raw bytes, a torch tensor or a numpy array into PCM16 little-endian bytes."""
    if isinstance(chunk, bytes | bytearray | memoryview):
        return bytes(chunk)
    torch = sys.modules.get("torch")  # Only the PyTorch runtime yields tensors
    if torch is not None and isinstance(chunk, torch.Tensor):
        chunk = chunk.detach().float().cpu().numpy()

    arr = np.asarray(chunk).reshape(-1)
    if arr.dtype != np.int16:
        arr = (np.clip(arr.astype(np.float32), -1.0, 1.0) * _INT16_MAX).astype("<i2")
    return arr.astype("<i2", copy=False).tobytes()


def encode_pcm16(chunk: Any) -> str:
    """Return a chunk as Base64 PCM16 little-endian."""
    return base64.b64encode(to_pcm16_bytes(chunk)).decode("ascii")


class PcmProducer:
    """Runs an engine chunk iterator on its own thread and hands out the PCM it produced.

    Sending a message can block (an HTTP upload, a slow client). Generating on a separate thread
    means that wait never pauses the engine; whatever piles up meanwhile goes out as one batch.
    """

    def __init__(self, chunks: Iterable[Any], max_batch_bytes: int = MAX_BATCH_BYTES) -> None:
        self._chunks = chunks
        self._max_batch_bytes = max_batch_bytes
        self._pending: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._produce, name="pcm-producer", daemon=True)

    def _produce(self) -> None:
        try:
            for chunk in self._chunks:
                self._pending.put(to_pcm16_bytes(chunk))
        except BaseException as exc:  # noqa: BLE001 - re-raised on the consumer thread
            self._pending.put(exc)
        else:
            self._pending.put(_STREAM_END)

    def start(self) -> None:
        """Start generating in the background."""
        self._thread.start()

    def join(self, timeout: float = PRODUCER_JOIN_TIMEOUT_SECONDS) -> None:
        """Wait for the producer thread to finish, if it was started."""
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def batches(self) -> Iterator[bytes]:
        """Yield PCM as it arrives, joining everything queued since the previous batch.

        Raises the engine's exception here if generation failed.
        """
        return iter_pcm_batches(self._pending, self._max_batch_bytes)


def iter_pcm_batches(
    pending: queue.SimpleQueue[Any], max_batch_bytes: int = MAX_BATCH_BYTES
) -> Iterator[bytes]:
    """Drain ``pending`` into batches of at most ``max_batch_bytes`` until the end marker.

    Audio queued before an engine failure is yielded first, then the failure is raised.
    """
    finished = False
    while not finished:
        batch = bytearray()
        item = pending.get()
        while True:
            if isinstance(item, BaseException):
                if batch:
                    yield bytes(batch)
                raise item
            if item is _STREAM_END:
                finished = True
                break
            batch += item
            if len(batch) >= max_batch_bytes:
                break
            try:
                item = pending.get_nowait()
            except queue.Empty:
                break
        if batch:
            yield bytes(batch)
