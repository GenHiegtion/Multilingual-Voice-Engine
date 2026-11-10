"""Run every job of a suite against a backend, saving WAVs and one JSON line per job.

Re-running into the same folder skips jobs that already succeeded, so an interrupted
or partly failed run can be resumed without paying for the finished jobs again.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import soundfile as sf

from eval.backends import Backend, SynthesisJob, make_backend
from eval.metrics import audio_metrics, block_metrics, stream_metrics
from eval.suite import Job, Suite

RESULTS_FILE = "results.jsonl"
BackendFactory = Callable[[str, str | None], Backend]


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def _finished_keys(results_path: Path) -> set[str]:
    if not results_path.exists():
        return set()
    done = set()
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("ok") and (results_path.parent / row["wav"]).exists():
            done.add(row["key"])
    return done


def run_suite(
    suite: Suite,
    out_dir: Path,
    backend_name: str = "runpod",
    variants: list[str] | None = None,
    cases: list[str] | None = None,
    seeds: list[int] | None = None,
    pitch: bool = True,
    backend_factory: BackendFactory = make_backend,
    log: Callable[[str], None] = print,
) -> Path:
    """Execute the suite and return the path of the results file."""
    jobs = suite.jobs(variants=variants, cases=cases, seeds=seeds)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(suite.path, out_dir / "suite.toml")
    results_path = out_dir / RESULTS_FILE
    finished = _finished_keys(results_path)

    run_info_path = out_dir / "run.json"
    if not run_info_path.exists():
        run_info_path.write_text(
            json.dumps(
                {
                    "suite": suite.name,
                    "backend": backend_name,
                    "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "local_commit": _git_commit(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    backends: dict[str | None, Backend] = {}
    todo = [j for j in jobs if j.key not in finished]
    # Read every reference clip up front so a missing file fails before any paid request
    ref_cache = {j.voice.id: j.voice.ref_audio_base64() for j in todo}
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run -> {out_dir}")
    try:
        with results_path.open("a", encoding="utf-8") as results:
            for n, job in enumerate(todo, 1):
                if job.variant.endpoint_id not in backends:
                    backends[job.variant.endpoint_id] = backend_factory(backend_name, job.variant.endpoint_id)
                row = _run_job(
                    suite, job, backends[job.variant.endpoint_id], ref_cache[job.voice.id], out_dir, pitch
                )
                results.write(json.dumps(row, ensure_ascii=False) + "\n")
                results.flush()
                status = (
                    f"{row['metrics'].get('duration_s', 0):.1f}s audio in {row['total_seconds']:.1f}s"
                    if row["ok"]
                    else f"ERROR {row['error']}"
                )
                log(f"[{n}/{len(todo)}] {job.key}: {status}")
    finally:
        for backend in backends.values():
            backend.close()
    return results_path


def _run_job(suite: Suite, job: Job, backend: Backend, ref_b64: str, out_dir: Path, pitch: bool) -> dict:
    params = suite.request_params(job.variant)
    stream = bool(params.pop("stream", True))
    synth_job = SynthesisJob(
        text=job.case.text,
        ref_audio_base64=ref_b64,
        language=job.case.language or suite.language,
        prompt_text=job.voice.prompt_text,
        seed=job.seed,
        stream=stream,
        params=params,
    )
    wav_rel = f"{job.key}.wav"
    row: dict[str, Any] = {
        "key": job.key,
        "variant": job.variant.id,
        "voice": job.voice.id,
        "case": job.case.id,
        "seed": job.seed,
        "text": job.case.text,
        "request": {"stream": stream, "language": synth_job.language, **params},
        "endpoint_id": job.variant.endpoint_id,
        "wav": wav_rel,
        "finished_at": None,
    }
    start = time.perf_counter()
    try:
        result = backend.synthesize(synth_job)
    except Exception as exc:  # noqa: BLE001 - one failed job must not stop the suite
        row.update(ok=False, error=f"{type(exc).__name__}: {exc}", total_seconds=time.perf_counter() - start)
        row["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        return row

    wav_path = out_dir / wav_rel
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(wav_path, result.audio, result.sample_rate, subtype="PCM_16")
    metrics = audio_metrics(result.audio, result.sample_rate, text=job.case.text, pitch=pitch)
    if stream:
        metrics.update(stream_metrics(result.arrivals))
    metrics.update(block_metrics(result.server_metrics))
    row.update(
        ok=True,
        job_id=result.job_id,
        total_seconds=round(result.total_seconds, 3),
        metrics=metrics,
        server_metrics=result.server_metrics,
        finished_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return row
