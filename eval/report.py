"""Turn one or more run folders into a side-by-side listening page and a summary table."""

from __future__ import annotations

import html
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.runner import RESULTS_FILE

# (metric key, column label, how rows combine). "abs" averages magnitudes, so +3 and -3 dB drift
# do not cancel out; "max" keeps the worst case.
SUMMARY_COLUMNS: list[tuple[str, str, str]] = [
    ("duration_s", "dur s", "mean"),
    ("patches_per_char", "patch/char", "mean"),
    ("rms_drift_db", "|RMS drift| dB", "abs"),
    ("rms_spread_db", "RMS spread dB", "mean"),
    ("hf_drift_db", "|HF drift| dB", "abs"),
    ("f0_window_sd_st", "F0 window SD st", "mean"),
    ("f0_range_st", "F0 range st", "mean"),
    ("noise_floor_db", "noise floor dB", "mean"),
    ("peak", "peak", "max"),
    ("clipped_samples", "clipped", "max"),
    ("max_block_s", "max block s", "max"),
    ("first_audio_s", "first audio s", "mean"),
    ("stalls", "stalls", "mean"),
    ("stall_seconds", "stall s", "mean"),
]
CELL_METRICS = ["duration_s", "patches_per_char", "rms_drift_db", "hf_drift_db", "f0_window_sd_st", "stalls"]


def load_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    """Latest row per job key in each run, labelled "<run folder>/<variant>" when comparing runs."""
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        path = run_dir / RESULTS_FILE
        if not path.exists():
            raise FileNotFoundError(f"No {RESULTS_FILE} in {run_dir}")
        latest: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                latest[row["key"]] = row
        for row in latest.values():
            row["label"] = f"{run_dir.name}/{row['variant']}" if len(run_dirs) > 1 else row["variant"]
            row["wav_path"] = (run_dir / row["wav"]).resolve()
            rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per label: successful and failed job counts plus combined metrics."""
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    summary: dict[str, dict[str, Any]] = {}
    for label, group in by_label.items():
        ok = [r for r in group if r.get("ok")]
        entry: dict[str, Any] = {"ok": len(ok), "failed": len(group) - len(ok)}
        for key, _, how in SUMMARY_COLUMNS:
            values = [r["metrics"][key] for r in ok if r["metrics"].get(key) is not None]
            if not values:
                entry[key] = None
            elif how == "abs":
                entry[key] = round(sum(abs(v) for v in values) / len(values), 2)
            elif how == "max":
                entry[key] = max(values)
            else:
                entry[key] = round(sum(values) / len(values), 3)
        summary[label] = entry
    return summary


def _fmt(value: Any) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


_STYLE = """
:root { --bg:#fbfaf8; --fg:#1d1d1b; --muted:#6b6862; --line:#e4e1db; --card:#ffffff; --bad:#b3261e; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161615; --fg:#ecebe8; --muted:#a19d96; --line:#33322f; --card:#1f1f1d; --bad:#f2b8b5; }
}
body { margin:0; padding:24px 16px 64px; background:var(--bg); color:var(--fg);
  font:14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:1400px; margin:0 auto; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:16px; margin:32px 0 8px; }
p.meta { color:var(--muted); margin:0 0 16px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; }
th, td { border-bottom:1px solid var(--line); padding:6px 8px; text-align:left; vertical-align:top; }
th { font-weight:600; color:var(--muted); white-space:nowrap; }
td.num { font-variant-numeric:tabular-nums; text-align:right; }
.case { background:var(--card); border:1px solid var(--line); border-radius:8px;
  padding:12px; margin:16px 0; }
.case .text { color:var(--muted); white-space:pre-wrap; margin:4px 0 12px; }
.grid td { min-width:260px; }
audio { width:100%; min-width:240px; }
.small { color:var(--muted); font-size:12px; font-variant-numeric:tabular-nums; }
.err { color:var(--bad); }
"""


def build_html(rows: list[dict[str, Any]], out_path: Path, title: str) -> str:
    """Render the page. Audio is linked by path relative to the page, not embedded."""
    labels = sorted({r["label"] for r in rows})
    summary = summarize(rows)
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head><body><main>",
        f"<h1>{html.escape(title)}</h1>",
        "<p class='meta'>Metrics flag likely problems; listen before deciding.</p>",
        "<h2>Summary</h2><div class='scroll'><table><tr><th>variant</th><th>ok</th><th>failed</th>",
        *(f"<th>{html.escape(label)}</th>" for _, label, _ in SUMMARY_COLUMNS),
        "</tr>",
    ]
    for label in labels:
        s = summary[label]
        parts.append(f"<tr><td>{html.escape(label)}</td><td class='num'>{s['ok']}</td>")
        parts.append(f"<td class='num'>{s['failed']}</td>")
        parts.extend(f"<td class='num'>{_fmt(s[key])}</td>" for key, _, _ in SUMMARY_COLUMNS)
        parts.append("</tr>")
    parts.append("</table></div><h2>Listen</h2>")

    groups: dict[tuple[str, str], dict[int, dict[str, dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    texts: dict[str, str] = {}
    for row in rows:
        groups[(row["case"], row["voice"])][row["seed"]][row["label"]] = row
        texts[row["case"]] = row["text"]

    for (case, voice), by_seed in sorted(groups.items()):
        parts.append(
            f"<section class='case'><strong>{html.escape(case)}</strong> · voice {html.escape(voice)}"
        )
        parts.append(f"<div class='text'>{html.escape(texts[case])}</div><div class='scroll'>")
        parts.append("<table class='grid'><tr><th>seed</th>")
        parts.extend(f"<th>{html.escape(label)}</th>" for label in labels)
        parts.append("</tr>")
        for seed, by_label in sorted(by_seed.items()):
            parts.append(f"<tr><td>{seed}</td>")
            for label in labels:
                row = by_label.get(label)
                if row is None:
                    parts.append("<td class='small'>not run</td>")
                elif not row.get("ok"):
                    parts.append(f"<td class='err small'>{html.escape(row.get('error', 'failed'))}</td>")
                else:
                    src = os.path.relpath(row["wav_path"], out_path.parent.resolve())
                    stats = " · ".join(
                        f"{k}={_fmt(row['metrics'].get(k))}" for k in CELL_METRICS if k in row["metrics"]
                    )
                    parts.append(
                        f"<td><audio controls preload='none' src='{html.escape(Path(src).as_posix())}'>"
                        f"</audio><div class='small'>{html.escape(stats)}</div></td>"
                    )
            parts.append("</tr>")
        parts.append("</table></div></section>")
    parts.append("</main></body></html>")
    return "".join(parts)


def write_report(run_dirs: list[Path], out_path: Path) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Write the HTML page and return its path with the per-variant summary."""
    rows = load_rows(run_dirs)
    title = "Eval: " + " vs ".join(d.name for d in run_dirs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(rows, out_path, title), encoding="utf-8")
    return out_path, summarize(rows)
