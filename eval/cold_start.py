"""Measure the cold start of a Modal app as a client sees it: ``python -m eval.cold_start``.

Each run waits until the app has scaled to zero, then sends two identical requests:

- cold: time to first audio including container start, model load and the first synthesis
- warm: the same on the now running container; the difference is the cost of the cold start

Works with every app that serves the ``/clone`` API, so two deployments can be compared.
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path

from eval.__main__ import EVAL_DIR, load_env_file
from eval.backends import Backend, SynthesisJob, SynthesisResult
from eval.backends.modal import ModalBackend

TEXT = "Xin chào các bạn! Hôm nay mình muốn kể cho mọi người nghe về một cuốn sách mà mình vừa đọc xong."
DEFAULT_IDLE_SECONDS = 120  # Scaledown window (30 s) plus a margin for the container to stop
MIN_COLD_START_SECONDS = 3.0  # Below this the container was most likely still running


def _first_audio(result: SynthesisResult) -> float:
    return result.arrivals[0].at_seconds


def _rtf(result: SynthesisResult) -> float:
    return result.total_seconds / (len(result.audio) / result.sample_rate)


def measure(
    backend: Backend,
    job: SynthesisJob,
    runs: int,
    idle_seconds: float,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Run the cold/warm pair ``runs`` times and return one row per run."""
    rows = []
    for n in range(1, runs + 1):
        print(f"[{n}/{runs}] waiting {idle_seconds:.0f}s for the app to scale to zero...", flush=True)
        sleep(idle_seconds)
        cold, warm = backend.synthesize(job), backend.synthesize(job)
        overhead = _first_audio(cold) - _first_audio(warm)
        row = {
            "cold_first_audio_s": round(_first_audio(cold), 2),
            "warm_first_audio_s": round(_first_audio(warm), 2),
            "cold_start_s": round(overhead, 2),
            "warm_rtf": round(_rtf(warm), 3),
            "was_cold": overhead >= MIN_COLD_START_SECONDS,
            "runtime": warm.server_metrics.get("runtime"),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.cold_start", description=__doc__.splitlines()[0])
    parser.add_argument("--url", help="app URL (default: MODAL_URL)")
    parser.add_argument("--ref", type=Path, default=EVAL_DIR / "voices" / "anya_2.mp3", help="reference clip")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--idle", type=float, default=DEFAULT_IDLE_SECONDS, help="seconds between runs")
    parser.add_argument("--env-file", type=Path, default=EVAL_DIR / ".env")
    args = parser.parse_args(argv)

    if args.env_file.exists():
        load_env_file(args.env_file)
    job = SynthesisJob(
        text=TEXT,
        ref_audio_base64=base64.b64encode(args.ref.read_bytes()).decode(),
        language="vi",
        seed=11,
        params={"timesteps": 10, "cfg_value": 2.0},
    )
    backend = ModalBackend.from_env(args.url)
    try:
        rows = measure(backend, job, args.runs, args.idle)
    finally:
        backend.close()

    valid = [r for r in rows if r["was_cold"]]
    if len(valid) < len(rows):
        print(f"{len(rows) - len(valid)} run(s) hit a warm container and are ignored; raise --idle")
    if not valid:
        return 1
    for key in ("cold_start_s", "cold_first_audio_s", "warm_first_audio_s", "warm_rtf"):
        print(f"median {key}: {statistics.median(r[key] for r in valid):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
