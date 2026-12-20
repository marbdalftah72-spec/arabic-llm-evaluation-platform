"""Command-line interface.

Examples:
  arabic-llm-eval demo
  arabic-llm-eval suites
  arabic-llm-eval eval --provider rule-based --suite builtin --out report.md
  arabic-llm-eval eval --provider oracle --dataset data/sample.jsonl --format json
  arabic-llm-eval score --prediction "القاهره" --reference "القاهرة"
  arabic-llm-eval normalize "إِنَّ الْعِلْمَ نُورٌ"
  arabic-llm-eval validate data/sample.jsonl
  arabic-llm-eval leaderboard --providers rule-based,echo,oracle --suite builtin
  arabic-llm-eval serve --port 8000
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .api import EvaluationAPI, serve
from .config import EvalConfig
from .datasets import dataset_stats, load_dataset
from .errors import EvalError
from .leaderboard import leaderboard_markdown, rank_reports
from .metrics import METRICS
from .providers import PROVIDER_REGISTRY, get_provider
from .reporting import write_report
from .runners import Evaluator
from .suites import get_suite, list_suites


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arabic-llm-eval",
        description="Arabic LLM Evaluation Platform (stdlib only)")
    parser.add_argument("--version", action="version",
                        version=f"arabic-llm-eval {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run the builtin suite with the rule-based baseline")
    sub.add_parser("suites", help="list builtin suites")
    sub.add_parser("metrics", help="list available metrics")

    p_eval = sub.add_parser("eval", help="evaluate a provider")
    p_eval.add_argument("--provider", default="rule-based",
                        choices=sorted(PROVIDER_REGISTRY))
    p_eval.add_argument("--suite", default="builtin", choices=list_suites())
    p_eval.add_argument("--dataset", default="", help="JSONL/JSON/CSV dataset path")
    p_eval.add_argument("--out", default="", help="report path (.md/.html/.csv/.json)")
    p_eval.add_argument("--judge", action="store_true", help="enable heuristic judge")
    p_eval.add_argument("--format", default="text", choices=["text", "json"])

    p_score = sub.add_parser("score", help="score one prediction/reference pair")
    p_score.add_argument("--prediction", required=True)
    p_score.add_argument("--reference", required=True)
    p_score.add_argument("--metrics", default="", help="comma-separated metric names")

    p_norm = sub.add_parser("normalize", help="normalize Arabic text")
    p_norm.add_argument("text")

    p_val = sub.add_parser("validate", help="validate a dataset file")
    p_val.add_argument("path")

    p_board = sub.add_parser("leaderboard", help="rank several providers")
    p_board.add_argument("--providers", default="rule-based,echo,oracle")
    p_board.add_argument("--suite", default="builtin", choices=list_suites())

    p_serve = sub.add_parser("serve", help="serve the JSON API (WSGI)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    return parser


def _print_report_summary(report, fmt: str = "text") -> None:
    if fmt == "json":
        summary = report.to_dict()
        summary.pop("results", None)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    print(f"model={report.model} suite={report.suite} n={report.n} "
          f"mean_primary={report.mean_primary:.4f} "
          f"errors={report.error_rate:.2%} latency_ms={report.mean_latency_ms:.1f}")
    for name, value in sorted(report.aggregate.items()):
        print(f"  {name}: {value:.4f}")
    for task, stats in report.by_task().items():
        print(f"  [{task}] n={int(stats['n'])} mean={stats['mean_primary']:.4f}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    api = EvaluationAPI()
    try:
        if args.command == "demo":
            report = api.evaluate_suite("rule-based", "builtin")
            _print_report_summary(report)
            print()
            print(api.report_markdown(report))
        elif args.command == "suites":
            for item in api.suites()["suites"]:
                print(f"{item['name']}: {item['n']} examples")
        elif args.command == "metrics":
            for name in sorted(METRICS):
                print(name)
        elif args.command == "eval":
            config = EvalConfig(use_judge=args.judge)
            provider = get_provider(args.provider)
            if args.dataset:
                examples = load_dataset(args.dataset)
                suite_name = args.dataset
            else:
                examples = get_suite(args.suite)
                suite_name = args.suite
            report = Evaluator(config).run(provider, examples, suite=suite_name)
            _print_report_summary(report, args.format)
            if args.out:
                path = write_report(report, args.out)
                print(f"report written to {path}", file=sys.stderr)
        elif args.command == "score":
            names = [m.strip() for m in args.metrics.split(",") if m.strip()] or None
            scores = api.score(args.prediction, args.reference, names)
            print(json.dumps(scores, ensure_ascii=False, indent=2))
        elif args.command == "normalize":
            print(json.dumps(api.normalize(args.text), ensure_ascii=False, indent=2))
        elif args.command == "validate":
            examples = load_dataset(args.path)
            stats = dataset_stats(examples)
            print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
            if stats["problems"]:
                print("VALIDATION PROBLEMS FOUND", file=sys.stderr)
                return 2
        elif args.command == "leaderboard":
            reports = []
            for name in [p.strip() for p in args.providers.split(",") if p.strip()]:
                reports.append(api.evaluate_suite(name, args.suite))
            print(leaderboard_markdown(rank_reports(reports)))
        elif args.command == "serve":  # pragma: no cover
            serve(args.host, args.port)
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
