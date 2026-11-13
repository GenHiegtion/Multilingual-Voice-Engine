"""HTTP layer for the Modal deployment: the shared Voice Cloning service behind FastAPI.

``POST /clone`` takes the same request object as the RunPod worker's ``input``.

- Streaming requests return NDJSON, one message per line, with the RunPod envelope:
  ``meta``, then ``audio`` (Base64 PCM16), then ``done``. A failure after streaming started
  ends the body with an ``error`` line.
- Whole-file requests (``"stream": false``) return the JSON result.
- Failures found before any audio (validation, reference clip, unhealthy GPU) return an HTTP
  error status with an ``error`` message body.

This module does not import Modal, so it can be tested and run anywhere.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from voice_engine.serving import CloneService, Message, ServingError, error_message

log = logging.getLogger("modal_web")

NDJSON_MEDIA_TYPE = "application/x-ndjson"
# Ask proxies to forward each line as it is written instead of buffering the body
STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

_SERVER_ERROR_STATUS = {"CUDA_OOM": 503, "INFERENCE_ERROR": 500}
_CLIENT_ERROR_STATUS = 400

_END = object()


def error_status(code: str) -> int:
    """HTTP status for a service error code: 5xx for server faults, 400 for request faults."""
    return _SERVER_ERROR_STATUS.get(code, _CLIENT_ERROR_STATUS)


def _error_response(err: ServingError) -> JSONResponse:
    return JSONResponse(error_message(err), status_code=error_status(err.code))


def _ndjson_line(message: Message) -> bytes:
    return (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


class _BlockingMessages:
    """Steps the service's blocking message iterator from worker threads, one step at a time.

    When the client disconnects, the response task is cancelled while a step may still be
    running on a worker thread, so the iterator cannot be closed right away. ``close_later``
    closes it once that step returns, which lets the service cancel the engine.
    """

    def __init__(self, messages: Iterator[Message]) -> None:
        self._messages = messages
        self._lock = threading.Lock()

    def step(self) -> Any:
        """Return the next message, or ``_END`` once the iterator is exhausted."""
        with self._lock:
            return next(self._messages, _END)

    def close(self) -> None:
        with self._lock:
            self._messages.close()

    def close_later(self) -> None:
        threading.Thread(target=self.close, name="clone-stream-close", daemon=True).start()


async def _stream_body(messages: _BlockingMessages, first: Message) -> AsyncIterator[bytes]:
    try:
        yield _ndjson_line(first)
        while True:
            try:
                message = await run_in_threadpool(messages.step)
            except ServingError:
                return  # The service yielded the matching error line before raising
            if message is _END:
                return
            yield _ndjson_line(message)
    finally:
        messages.close_later()


async def _read_payload(request: Request) -> Any:
    try:
        return await request.json()
    except ValueError as err:
        raise ServingError("INVALID_PARAM", "Request body must be a JSON object") from err


def create_web_app(service: CloneService, runtime_info: dict[str, Any] | None = None) -> FastAPI:
    """Return the FastAPI app that serves ``service``."""
    app = FastAPI(title="Voice Cloning", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "runtime": runtime_info or {}}

    @app.post("/clone")
    async def clone(request: Request) -> Any:
        try:
            payload = await _read_payload(request)
        except ServingError as err:
            return _error_response(err)

        messages = _BlockingMessages(service.handle(payload))
        try:
            first = await run_in_threadpool(messages.step)
            if first is not _END and first.get("type") == "error":
                # Failed before any audio: the next step raises the matching ServingError
                await run_in_threadpool(messages.step)
                return JSONResponse(first, status_code=error_status(first["error_code"]))
        except ServingError as err:
            return _error_response(err)

        if first is _END:
            log.error("Voice Cloning service returned no message")
            return _error_response(ServingError("INFERENCE_ERROR", "Internal error during audio synthesis"))
        if first.get("type") != "meta":
            messages.close()
            return JSONResponse(first)  # Whole-file result
        return StreamingResponse(
            _stream_body(messages, first), media_type=NDJSON_MEDIA_TYPE, headers=STREAM_HEADERS
        )

    return app
