"""Report rendering: Markdown, HTML (RTL), JSON, CSV, and run comparison."""
from __future__ import annotations

import csv
import html
import io
import json
from pathlib import Path
from typing import Dict, List, Sequence, Union

from .models import RunReport
from .statistics import paired_comparison


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def to_json(report: RunReport, *, indent: int = 2) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False, indent=indent)


def to_markdown(report: RunReport, *, max_failures: int = 10) -> str:
    lines: List[str] = [
        f"# تقرير تقييم — {report.model}",
        "",
        f"- **Run:** `{report.run_id}`",
        f"- **Suite:** {report.suite}",
        f"- **Created:** {report.created_at}",
        f"- **Examples:** {report.n}",
        f"- **Mean primary score:** {_fmt(report.mean_primary)}",
        f"- **Error rate:** {_fmt(report.error_rate)}",
        f"- **Mean latency (ms):** {report.mean_latency_ms:.1f}",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Score |",
        "|---|---|",
    ]
    for name, value in sorted(report.aggregate.items()):
        lines.append(f"| {name} | {_fmt(value)} |")
    lines += ["", "## By task", "", "| Task | n | Mean primary |", "|---|---|---|"]
    for task, stats in report.by_task().items():
        lines.append(f"| {task} | {int(stats['n'])} | {_fmt(stats['mean_primary'])} |")
    failures = report.failures()
    lines += ["", f"## Failures ({len(failures)})", ""]
    for item in failures[:max_failures]:
        lines.append(
            f"- `{item.example.id}` ({item.example.task.value}) "
            f"score={_fmt(item.primary_score)} — prompt: {item.example.prompt[:80]} "
            f"| expected: {item.example.reference[:60]} "
            f"| got: {item.prediction.output[:60]}"
        )
    if not failures:
        lines.append("No failures below threshold.")
    return "\n".join(lines) + "\n"


def to_html(report: RunReport) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{_fmt(value)}</td></tr>"
        for name, value in sorted(report.aggregate.items())
    )
    task_rows = "".join(
        f"<tr><td>{html.escape(task)}</td><td>{int(s['n'])}</td>"
        f"<td>{_fmt(s['mean_primary'])}</td></tr>"
        for task, s in report.by_task().items()
    )
    failure_items = "".join(
        f"<li><code>{html.escape(r.example.id)}</code> "
        f"{html.escape(r.example.prompt[:90])} — "
        f"expected: {html.escape(r.example.reference[:60])} / "
        f"got: {html.escape(r.prediction.output[:60])}</li>"
        for r in report.failures()[:20]
    ) or "<li>No failures.</li>"
    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head><meta charset="utf-8">
<title>تقرير تقييم — {html.escape(report.model)}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem;line-height:1.7}}
table{{border-collapse:collapse;margin:1rem 0}}
td,th{{border:1px solid #ccc;padding:.4rem .8rem;text-align:right}}
code{{direction:ltr;unicode-bidi:embed}}
</style></head>
<body>
<h1>تقرير تقييم — {html.escape(report.model)}</h1>
<p>Run <code>{html.escape(report.run_id)}</code> · Suite {html.escape(report.suite)} ·
{report.n} examples · mean primary <strong>{_fmt(report.mean_primary)}</strong></p>
<h2>Aggregate metrics</h2>
<table><tr><th>Metric</th><th>Score</th></tr>{rows}</table>
<h2>By task</h2>
<table><tr><th>Task</th><th>n</th><th>Mean primary</th></tr>{task_rows}</table>
<h2>Failures</h2>
<ul>{failure_items}</ul>
</body></html>
"""


def to_csv(report: RunReport) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    metric_names = sorted({k for r in report.results for k in r.scores})
    writer.writerow(["example_id", "task", "prompt", "reference", "output",
                     "primary_score", "latency_ms", "error", *metric_names])
    for r in report.results:
        writer.writerow([
            r.example.id, r.example.task.value, r.example.prompt,
            r.example.reference, r.prediction.output,
            _fmt(r.primary_score), f"{r.prediction.latency_ms:.2f}",
            r.prediction.error,
            *[_fmt(r.scores.get(name, 0.0)) for name in metric_names],
        ])
    return buffer.getvalue()


def write_report(report: RunReport, path: Union[str, Path]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    if suffix == ".md":
        content = to_markdown(report)
    elif suffix in (".html", ".htm"):
        content = to_html(report)
    elif suffix == ".csv":
        content = to_csv(report)
    else:
        content = to_json(report)
    target.write_text(content, encoding="utf-8")
    return target


def compare_reports(a: RunReport, b: RunReport) -> Dict[str, object]:
    """Paired comparison on shared example ids."""
    scores_a = {r.example.id: r.primary_score for r in a.results}
    scores_b = {r.example.id: r.primary_score for r in b.results}
    shared = sorted(set(scores_a) & set(scores_b))
    paired = paired_comparison([scores_a[i] for i in shared],
                               [scores_b[i] for i in shared])
    metric_diff = {
        name: a.aggregate.get(name, 0.0) - b.aggregate.get(name, 0.0)
        for name in sorted(set(a.aggregate) | set(b.aggregate))
    }
    return {
        "model_a": a.model, "model_b": b.model,
        "shared_examples": len(shared),
        "paired": paired,
        "metric_diff_a_minus_b": metric_diff,
        "winner": a.model if paired["mean_diff"] > 0 else (
            b.model if paired["mean_diff"] < 0 else "tie"),
    }


def comparison_markdown(comparison: Dict[str, object]) -> str:
    paired = comparison["paired"]  # type: ignore[assignment]
    lines = [
        f"# {comparison['model_a']} vs {comparison['model_b']}",
        "",
        f"- Shared examples: {comparison['shared_examples']}",
        f"- Mean A: {_fmt(paired['mean_a'])} · Mean B: {_fmt(paired['mean_b'])}",
        f"- Wins A/B/ties: {int(paired['wins_a'])}/{int(paired['wins_b'])}/{int(paired['ties'])}",
        f"- Winner: **{comparison['winner']}**",
        "",
        "| Metric | A − B |",
        "|---|---|",
    ]
    for name, diff in sorted(comparison["metric_diff_a_minus_b"].items()):  # type: ignore[attr-defined]
        lines.append(f"| {name} | {diff:+.4f} |")
    return "\n".join(lines) + "\n"
