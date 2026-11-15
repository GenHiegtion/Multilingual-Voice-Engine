"""Command line entry point: python -m eval {run,report,analyze} ...

Nothing here loads the model; synthesis happens on the remote backend.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import soundfile as sf

EVAL_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVAL_DIR / "runs"


def load_env_file(path: Path) -> None:
    """Minimal KEY=VALUE reader; never overrides variables already set in the shell."""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _print_summary(summary: dict[str, dict]) -> None:
    """Metrics as rows and variants as columns, so the table stays readable in narrow terminals."""
    from rich.console import Console
    from rich.table import Table

    from eval.report import SUMMARY_COLUMNS

    def fmt(v: object) -> str:
        return "–" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)

    table = Table()
    table.add_column("metric")
    for name in summary:
        table.add_column(name, justify="right")
    table.add_row("ok / failed", *(f"{s['ok']} / {s['failed']}" for s in summary.values()))
    for key, label, _ in SUMMARY_COLUMNS:
        table.add_row(label, *(fmt(s[key]) for s in summary.values()))
    Console().print(table)


def cmd_run(args: argparse.Namespace) -> int:
    from eval.report import write_report
    from eval.runner import run_suite
    from eval.suite import load_suite

    suite = load_suite(args.suite)
    out_dir = args.out or RUNS_DIR / f"{suite.name}-{datetime.now():%Y%m%d-%H%M%S}"
    run_suite(
        suite,
        out_dir,
        backend_name=args.backend,
        variants=args.variant,
        cases=args.case,
        seeds=args.seed,
        pitch=not args.no_pitch,
    )
    report, summary = write_report([out_dir], out_dir / "report.html")
    _print_summary(summary)
    print(f"Report: {report}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from eval.report import write_report

    default = (
        args.runs[0] / "report.html"
        if len(args.runs) == 1
        else RUNS_DIR / f"compare-{datetime.now():%Y%m%d-%H%M%S}.html"
    )
    report, summary = write_report(args.runs, args.out or default)
    _print_summary(summary)
    print(f"Report: {report}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    from eval.metrics import audio_metrics

    text = args.text_file.read_text(encoding="utf-8") if args.text_file else None
    for path in args.wavs:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        metrics = audio_metrics(audio, sr, text=text, pitch=not args.no_pitch)
        print(json.dumps({"file": str(path), **metrics}, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval", description=__doc__)
    parser.add_argument(
        "--env-file",
        type=Path,
        help="KEY=VALUE file with backend credentials (default: eval/.env if present)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a suite against a backend, then write report.html")
    run.add_argument("suite", type=Path)
    run.add_argument(
        "--out", type=Path, help="run folder; reuse one to resume (default: eval/runs/<name>-<time>)"
    )
    run.add_argument("--backend", default="runpod")
    run.add_argument("--variant", action="append", help="only this variant id (repeatable)")
    run.add_argument("--case", action="append", help="only this case id (repeatable)")
    run.add_argument("--seed", type=int, action="append", help="only this seed (repeatable)")
    run.add_argument("--no-pitch", action="store_true", help="skip pitch tracking (faster)")
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="build a listening page from one or more run folders")
    report.add_argument("runs", type=Path, nargs="+")
    report.add_argument("-o", "--out", type=Path)
    report.set_defaults(func=cmd_report)

    analyze = sub.add_parser("analyze", help="print metrics for existing WAV files (no synthesis)")
    analyze.add_argument("wavs", type=Path, nargs="+")
    analyze.add_argument("--text-file", type=Path, help="source text, enables patches_per_char")
    analyze.add_argument("--no-pitch", action="store_true")
    analyze.set_defaults(func=cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    env_file = args.env_file or (EVAL_DIR / ".env")
    if args.env_file or env_file.exists():
        load_env_file(env_file)
    from eval.backends import BackendError
    from eval.suite import SuiteError

    try:
        return args.func(args)
    except (BackendError, SuiteError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
