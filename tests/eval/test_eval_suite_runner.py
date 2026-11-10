"""Suite parsing, the run loop (with resume) and the HTML report, using a fake backend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.backends.base import AudioArrival, BackendError, SynthesisJob, SynthesisResult
from eval.report import write_report
from eval.runner import run_suite
from eval.suite import SuiteError, load_suite

SUITE = """
name = "t"
language = "vi"
seeds = [1, 2]
[defaults]
stream = true
timesteps = 10
[[voices]]
id = "v"
ref_audio = "ref.wav"
[[cases]]
id = "a"
text = "Xin chào các bạn."
[[cases]]
id = "b"
text = "Tạm biệt."
[[variants]]
id = "base"
[[variants]]
id = "t20"
params = { timesteps = 20 }
"""


class FakeBackend:
    name = "fake"

    def __init__(self, fail_case: str | None = None) -> None:
        self.jobs: list[SynthesisJob] = []
        self.fail_case = fail_case

    def synthesize(self, job: SynthesisJob) -> SynthesisResult:
        self.jobs.append(job)
        if self.fail_case and job.text == self.fail_case:
            raise BackendError("boom")
        audio = (0.2 * np.sin(np.arange(16000) / 5)).astype(np.float32)
        return SynthesisResult(audio=audio, sample_rate=16000, job_id="j", arrivals=[AudioArrival(0.5, 1.0)])

    def close(self) -> None:
        pass


@pytest.fixture
def suite_path(tmp_path: Path) -> Path:
    (tmp_path / "ref.wav").write_bytes(b"RIFF")
    path = tmp_path / "s.toml"
    path.write_text(SUITE, encoding="utf-8")
    return path


def test_jobs_expand_and_filter(suite_path: Path) -> None:
    suite = load_suite(suite_path)
    assert len(suite.jobs()) == 2 * 1 * 2 * 2
    assert {j.key for j in suite.jobs(variants=["t20"], cases=["b"])} == {"t20/v__b__s1", "t20/v__b__s2"}
    assert len(suite.jobs(cases=["a"], seeds=[2])) == 2
    assert suite.request_params(suite.variants[1]) == {"stream": True, "timesteps": 20}
    with pytest.raises(SuiteError, match="Unknown case"):
        suite.jobs(cases=["zzz"])


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    path = tmp_path / "s.toml"
    path.write_text(SUITE + '[[cases]]\nid = "a"\ntext = "x"\n', encoding="utf-8")
    with pytest.raises(SuiteError, match="Duplicate case"):
        load_suite(path)


def test_run_writes_results_and_resumes(suite_path: Path, tmp_path: Path) -> None:
    suite = load_suite(suite_path)
    out = tmp_path / "run"
    first = FakeBackend(fail_case="Tạm biệt.")
    run_suite(suite, out, backend_factory=lambda name, ep: first, pitch=False, log=lambda _: None)

    rows = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 8
    assert sum(r["ok"] for r in rows) == 4
    ok = next(r for r in rows if r["ok"] and r["variant"] == "t20")
    assert ok["request"] == {"stream": True, "language": "vi", "timesteps": 20}
    assert (out / ok["wav"]).exists()
    assert ok["metrics"]["first_audio_s"] == 0.5
    assert first.jobs[0].params == {"timesteps": 10} and first.jobs[0].stream is True

    # Second run only retries the failed jobs
    second = FakeBackend()
    run_suite(suite, out, backend_factory=lambda name, ep: second, pitch=False, log=lambda _: None)
    assert len(second.jobs) == 4
    assert all(j.text == "Tạm biệt." for j in second.jobs)

    report, summary = write_report([out], out / "report.html")
    assert summary["base"] == {**summary["base"], "ok": 4, "failed": 0}
    page = report.read_text(encoding="utf-8")
    assert "base/v__a__s1.wav" in page and "Tạm biệt." in page


def test_compare_two_runs_labels_by_folder(suite_path: Path, tmp_path: Path) -> None:
    suite = load_suite(suite_path)
    for name in ("before", "after"):
        run_suite(
            suite,
            tmp_path / name,
            variants=["base"],
            backend_factory=lambda n, e: FakeBackend(),
            pitch=False,
            log=lambda _: None,
        )
    _, summary = write_report([tmp_path / "before", tmp_path / "after"], tmp_path / "cmp.html")
    assert set(summary) == {"before/base", "after/base"}
    assert "before/base/v__a__s1.wav" in (tmp_path / "cmp.html").read_text(encoding="utf-8")
