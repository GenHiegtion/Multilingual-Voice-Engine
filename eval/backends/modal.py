"""Modal backend speaking the HTTP API of src/modal_web.py (deploy/modal branch).

Streaming: POST /clone returns NDJSON lines (meta, audio as Base64 PCM16, then done or error)
while synthesis runs. Whole file: the same request with ``"stream": false`` returns JSON.
Requests carry a Modal proxy token; errors found before any audio come back as an HTTP status.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from typing import Any

import httpx
import numpy as np
import soundfile as sf

from eval.backends.base import AudioArrival, BackendError, SynthesisJob, SynthesisResult

# The first response bytes wait for a cold start (about 100 s on an L40S), so reads may block
# that long; once audio flows, the same limit catches a stalled stream.
COLD_START_TIMEOUT = 300.0
CONNECT_TIMEOUT = 10.0
HARD_TIMEOUT = 900.0
DEFAULT_SAMPLE_RATE = 48000


class ModalBackend:
    """Synchronous client for one deployed Modal Voice Cloning app."""

    name = "modal"

    def __init__(
        self,
        url: str,
        token_id: str,
        token_secret: str,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not url:
            raise BackendError("MODAL_URL is not set")
        if not (token_id and token_secret):
            raise BackendError("MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET must both be set")
        self.base_url = url.rstrip("/")
        self._http = httpx.Client(
            # Custom headers instead of Authorization: httpx keeps them when following redirects
            headers={"Modal-Key": token_id, "Modal-Secret": token_secret},
            timeout=httpx.Timeout(COLD_START_TIMEOUT, connect=CONNECT_TIMEOUT),
            # Modal answers a whole-file request that runs past its HTTP limit with a redirect
            follow_redirects=True,
            transport=transport,
        )

    @classmethod
    def from_env(cls, endpoint_id: str | None = None) -> ModalBackend:
        """Build from MODAL_URL and the proxy token variables. A variant's endpoint_id is a URL."""
        return cls(
            url=endpoint_id or os.environ.get("MODAL_URL", ""),
            token_id=os.environ.get("MODAL_PROXY_TOKEN_ID", ""),
            token_secret=os.environ.get("MODAL_PROXY_TOKEN_SECRET", ""),
        )

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _payload(job: SynthesisJob) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": job.text,
            "ref_audio_base64": job.ref_audio_base64,
            "stream": job.stream,
            "language": job.language,
            **job.params,
        }
        if job.prompt_text:
            payload["prompt_text"] = job.prompt_text
        if job.seed is not None:
            payload["seed"] = job.seed
        return payload

    @staticmethod
    def _http_error(response: httpx.Response) -> BackendError:
        if response.status_code == 401:
            return BackendError("HTTP 401: the Modal proxy token is missing or wrong")
        try:
            body = response.json()
        except ValueError:
            return BackendError(f"HTTP {response.status_code}: {response.text[:500]}")
        if isinstance(body, dict) and "error_code" in body:
            return BackendError(f"HTTP {response.status_code} {body['error_code']}: {body.get('message')}")
        return BackendError(f"HTTP {response.status_code}: {str(body)[:500]}")

    # ---------------------------------------------------------------- synthesis
    def synthesize(self, job: SynthesisJob) -> SynthesisResult:
        try:
            return self._stream(job) if job.stream else self._whole_file(job)
        except httpx.HTTPError as exc:
            raise BackendError(f"POST /clone failed: {type(exc).__name__}: {exc}") from exc

    def _stream(self, job: SynthesisJob) -> SynthesisResult:
        start = time.perf_counter()
        sample_rate = DEFAULT_SAMPLE_RATE
        pcm = bytearray()
        arrivals: list[AudioArrival] = []
        server_metrics: dict[str, Any] | None = None

        # Leaving this block early closes the connection, which cancels synthesis on the server
        with self._http.stream("POST", f"{self.base_url}/clone", json=self._payload(job)) as response:
            if response.status_code != 200:
                response.read()
                raise self._http_error(response)
            for line in response.iter_lines():
                received_at = time.perf_counter() - start
                if received_at > HARD_TIMEOUT:
                    raise BackendError(f"stream exceeded {HARD_TIMEOUT:.0f}s")
                if not line.strip():
                    continue
                message = json.loads(line)
                kind = message.get("type")
                if kind == "meta":
                    sample_rate = int(message.get("sample_rate", sample_rate))
                elif kind == "audio":
                    piece = base64.b64decode(message["chunk"])
                    pcm += piece
                    arrivals.append(AudioArrival(received_at, len(piece) / 2 / sample_rate))
                elif kind == "done":
                    server_metrics = message.get("metrics") or {}
                    break
                elif kind == "error":
                    raise BackendError(f"{message.get('error_code')}: {message.get('message')}")

        if server_metrics is None:
            raise BackendError("stream ended without a done message (connection dropped)")
        audio = np.frombuffer(bytes(pcm), dtype="<i2").astype(np.float32) / 32768.0
        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            server_metrics=server_metrics,
            arrivals=arrivals,
            total_seconds=time.perf_counter() - start,
        )

    def _whole_file(self, job: SynthesisJob) -> SynthesisResult:
        start = time.perf_counter()
        response = self._http.post(f"{self.base_url}/clone", json=self._payload(job))
        if response.status_code != 200:
            raise self._http_error(response)
        output = response.json()
        if "audio_base64" not in output:
            raise BackendError(f"response has no audio: {str(output)[:500]}")
        audio, sample_rate = sf.read(io.BytesIO(base64.b64decode(output["audio_base64"])), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        total = time.perf_counter() - start
        return SynthesisResult(
            audio=audio,
            sample_rate=int(sample_rate),
            server_metrics=output.get("metrics") or {},
            arrivals=[AudioArrival(total, len(audio) / sample_rate)],
            total_seconds=total,
        )
