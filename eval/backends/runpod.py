"""RunPod Serverless backend speaking the protocol of src/runpod_handler.py (deploy branch).

Streaming: POST /run, then poll /stream/{id} for meta, audio (base64 PCM16) and done items.
Batch: POST /runsync, falling back to /status/{id} polling while the worker warms up.
"""

from __future__ import annotations

import base64
import contextlib
import io
import os
import time
from typing import Any

import httpx
import numpy as np
import soundfile as sf

from eval.backends.base import AudioArrival, BackendError, SynthesisJob, SynthesisResult

DEFAULT_POLL_INTERVAL = 0.1
COLD_START_TIMEOUT = 300.0  # seconds before the first stream item, covers worker cold starts
IDLE_TIMEOUT = 60.0  # seconds without new stream items once audio has started
HARD_TIMEOUT = 900.0


class RunpodBackend:
    """Synchronous client for one RunPod Serverless endpoint."""

    name = "runpod"

    def __init__(
        self,
        api_key: str,
        endpoint_id: str | None = None,
        base_url: str | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise BackendError("RUNPOD_API_KEY is not set")
        if not (base_url or endpoint_id):
            raise BackendError("Set RUNPOD_ENDPOINT_ID or RUNPOD_BASE_URL")
        self.base_url = (base_url or f"https://api.runpod.ai/v2/{endpoint_id}").rstrip("/")
        self.poll_interval = poll_interval
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(60.0),
            transport=transport,
        )

    @classmethod
    def from_env(cls, endpoint_id: str | None = None) -> RunpodBackend:
        """Build from RUNPOD_API_KEY plus RUNPOD_ENDPOINT_ID / RUNPOD_BASE_URL (endpoint_id wins)."""
        return cls(
            api_key=os.environ.get("RUNPOD_API_KEY", ""),
            endpoint_id=endpoint_id or os.environ.get("RUNPOD_ENDPOINT_ID"),
            base_url=None if endpoint_id else os.environ.get("RUNPOD_BASE_URL"),
        )

    def close(self) -> None:
        self._http.close()

    # ------------------------------------------------------------------ helpers
    def _payload(self, job: SynthesisJob) -> dict[str, Any]:
        inp: dict[str, Any] = {
            "text": job.text,
            "ref_audio_base64": job.ref_audio_base64,
            "stream": job.stream,
            "language": job.language,
            **job.params,
        }
        if job.prompt_text:
            inp["prompt_text"] = job.prompt_text
        if job.seed is not None:
            inp["seed"] = job.seed
        return {"input": inp}

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            res = self._http.request(method, f"{self.base_url}{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise BackendError(f"{method} {path} failed: {exc}") from exc
        if res.is_error:
            raise BackendError(f"{method} {path} returned HTTP {res.status_code}: {res.text[:500]}")
        return res.json()

    def _cancel(self, job_id: str) -> None:
        with contextlib.suppress(httpx.HTTPError):
            self._http.post(f"{self.base_url}/cancel/{job_id}")

    @staticmethod
    def _raise_for_status(data: dict[str, Any], job_id: str) -> None:
        status = data.get("status")
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise BackendError(f"job {job_id} {status}: {data.get('error') or data.get('output')}")

    # ---------------------------------------------------------------- synthesis
    def synthesize(self, job: SynthesisJob) -> SynthesisResult:
        return self._stream(job) if job.stream else self._batch(job)

    def _stream(self, job: SynthesisJob) -> SynthesisResult:
        start = time.perf_counter()
        job_id = self._request("POST", "/run", json=self._payload(job)).get("id")
        if not job_id:
            raise BackendError("RunPod did not return a job id")

        sample_rate = 48000
        pcm = bytearray()
        arrivals: list[AudioArrival] = []
        server_metrics: dict[str, Any] = {}
        last_item = None
        finished = False
        try:
            while not finished:
                now = time.perf_counter()
                if now - start > HARD_TIMEOUT:
                    raise BackendError(f"job {job_id} exceeded {HARD_TIMEOUT:.0f}s")
                if last_item is None and now - start > COLD_START_TIMEOUT:
                    raise BackendError(f"job {job_id} produced nothing within {COLD_START_TIMEOUT:.0f}s")
                if last_item is not None and now - last_item > IDLE_TIMEOUT:
                    raise BackendError(f"job {job_id} stalled for {IDLE_TIMEOUT:.0f}s")

                data = self._request("GET", f"/stream/{job_id}")
                self._raise_for_status(data, job_id)
                received_at = time.perf_counter() - start
                for entry in data.get("stream") or []:
                    item = entry.get("output", entry)
                    last_item = time.perf_counter()
                    kind = item.get("type")
                    if kind == "meta":
                        sample_rate = int(item.get("sample_rate", sample_rate))
                    elif kind == "audio":
                        piece = base64.b64decode(item["chunk"])
                        pcm += piece
                        arrivals.append(AudioArrival(received_at, len(piece) / 2 / sample_rate))
                    elif kind == "done":
                        server_metrics = item.get("metrics") or {}
                        finished = True
                    elif kind == "error":
                        raise BackendError(f"{item.get('error_code')}: {item.get('message')}")
                if data.get("status") == "COMPLETED":
                    finished = True
                if not finished:
                    time.sleep(self.poll_interval)
        except BaseException:
            self._cancel(job_id)
            raise

        audio = np.frombuffer(bytes(pcm), dtype="<i2").astype(np.float32) / 32768.0
        return SynthesisResult(
            audio=audio,
            sample_rate=sample_rate,
            job_id=job_id,
            server_metrics=server_metrics,
            arrivals=arrivals,
            total_seconds=time.perf_counter() - start,
        )

    def _batch(self, job: SynthesisJob) -> SynthesisResult:
        start = time.perf_counter()
        data = self._request("POST", "/runsync", json=self._payload(job))
        job_id = data.get("id")
        while data.get("status") in ("IN_QUEUE", "IN_PROGRESS"):
            if time.perf_counter() - start > HARD_TIMEOUT:
                if job_id:
                    self._cancel(job_id)
                raise BackendError(f"job {job_id} exceeded {HARD_TIMEOUT:.0f}s")
            time.sleep(max(self.poll_interval, 0.5))
            data = self._request("GET", f"/status/{job_id}")
        self._raise_for_status(data, job_id)

        output = data.get("output") or {}
        if "audio_base64" not in output:
            raise BackendError(f"job {job_id} returned no audio: {output}")
        audio, sample_rate = sf.read(io.BytesIO(base64.b64decode(output["audio_base64"])), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        total = time.perf_counter() - start
        return SynthesisResult(
            audio=audio,
            sample_rate=int(sample_rate),
            job_id=job_id,
            server_metrics=output.get("metrics") or {},
            arrivals=[AudioArrival(total, len(audio) / sample_rate)],
            total_seconds=total,
        )
