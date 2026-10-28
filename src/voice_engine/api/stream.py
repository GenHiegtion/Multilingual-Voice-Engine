"""Async streaming queue helper with cancel_event and safe client disconnection handling."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterator

from fastapi import Request

from voice_engine.core.exceptions import InferenceTimeoutError

log = logging.getLogger("voice_engine.api.stream")


async def stream_audio_chunks(
    generator_fn: Callable[[threading.Event], Iterator[bytes]],
    lock: asyncio.Lock,
    deadline: float,
    request: Request | None = None,
    cleanup_fn: Callable[[], None] | None = None,
) -> AsyncIterator[bytes]:
    """Yield audio chunks in real-time with inference lock management and disconnect safety.

    Args:
        generator_fn: Factory function taking cancel_event and yielding audio bytes.
        lock: Shared asyncio.Lock protecting model inference.
        deadline: Timeout threshold in seconds between chunks.
        request: Optional FastAPI Request to check for client disconnection.
        cleanup_fn: Optional cleanup callback (e.g. removing temporary upload files).
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | None | Exception] = asyncio.Queue(maxsize=16)
    cancel_event = threading.Event()

    def _worker() -> None:
        try:
            for chunk in generator_fn(cancel_event):
                if cancel_event.is_set():
                    break
                # Put chunk to queue in non-blocking increments checking cancel_event
                while not cancel_event.is_set():
                    try:
                        fut = asyncio.run_coroutine_threadsafe(
                            asyncio.wait_for(queue.put(chunk), timeout=0.2), loop
                        )
                        fut.result()
                        break
                    except TimeoutError:
                        continue
        except Exception as err:
            if not cancel_event.is_set():
                asyncio.run_coroutine_threadsafe(queue.put(err), loop).result()
        finally:
            asyncio.run_coroutine_threadsafe(queue.put(None), loop).result()

    async with lock:
        worker_future = loop.run_in_executor(None, _worker)
        try:
            while True:
                if request is not None and await request.is_disconnected():
                    log.info("Client disconnected during streaming response.")
                    cancel_event.set()
                    break

                try:
                    item = await asyncio.wait_for(queue.get(), timeout=deadline)
                except TimeoutError as err:
                    log.error("Streaming synthesis timed out after %fs", deadline)
                    cancel_event.set()
                    raise InferenceTimeoutError(f"Streaming inference timed out after {deadline}s") from err

                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item

                yield item

        except (GeneratorExit, asyncio.CancelledError):
            log.info("Streaming response cancelled by client or consumer.")
            cancel_event.set()
            raise
        finally:
            cancel_event.set()
            # Drain queue to unblock any pending worker puts
            while not queue.empty():
                try:
                    queue.get_nowait()
                except Exception:
                    break
            # Wait briefly for worker thread to exit
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(worker_future), timeout=1.0)

            if cleanup_fn is not None:
                try:
                    cleanup_fn()
                except Exception as exc:
                    log.warning("Streaming cleanup callback failed: %s", exc)
