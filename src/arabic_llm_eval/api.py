"""API-like interface: an in-process facade plus a stdlib WSGI JSON app.

Endpoints (WSGI):
  GET  /health            -> {"status": "ok", "version": ...}
  GET  /suites            -> {"suites": [...]}
  GET  /metrics           -> {"metrics": [...]}
  POST /score             -> {"prediction": ..., "reference": ...} scored
  POST /normalize         -> {"text": ...} normalized + dialect + ratio
  POST /evaluate          -> {"provider": "rule-based", "suite": "builtin"} run summary
  POST /safety            -> {"text": ...} safety report
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import __version__
from .arabic_text import arabic_ratio, best_dialect, detect_dialect, normalize_arabic
from .config import EvalConfig
from .datasets import dataset_stats
from .errors import EvalError, ValidationError
from .leaderboard import leaderboard_markdown, rank_reports
from .metrics import METRICS, score_pair
from .models import Example, RunReport
from .providers import get_provider
from .reporting import compare_reports, to_markdown
from .runners import Evaluator
from .safety import safety_report
from .suites import get_suite, list_suites
from .validation import require_fields


class EvaluationAPI:
    """Facade used by the CLI, the WSGI app and embedding applications."""

    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = (config or EvalConfig()).validate()
        self.history: List[RunReport] = []

    def health(self) -> Dict[str, Any]:
        return {"status": "ok", "version": __version__,
                "suites": list_suites(), "metrics": sorted(METRICS)}

    def suites(self) -> Dict[str, Any]:
        return {"suites": [
            {"name": name, "n": len(get_suite(name))} for name in list_suites()
        ]}

    def score(self, prediction: str, reference: str,
              metrics: Optional[Sequence[str]] = None) -> Dict[str, float]:
        return score_pair(prediction, reference, metrics)

    def normalize(self, text: str) -> Dict[str, Any]:
        return {
            "original": text,
            "normalized": normalize_arabic(text),
            "arabic_ratio": arabic_ratio(text),
            "dialect": best_dialect(text),
            "dialect_scores": detect_dialect(text),
        }

    def safety(self, text: str, source: str = "") -> Dict[str, Any]:
        return safety_report(text, source=source)

    def evaluate_suite(self, provider_name: str = "rule-based",
                       suite: str = "builtin",
                       config: Optional[EvalConfig] = None) -> RunReport:
        provider = get_provider(provider_name)
        report = Evaluator(config or self.config).run(
            provider, get_suite(suite), suite=suite)
        self.history.append(report)
        return report

    def evaluate_examples(self, provider_name: str,
                          examples: Sequence[Example],
                          suite: str = "custom") -> RunReport:
        provider = get_provider(provider_name)
        report = Evaluator(self.config).run(provider, examples, suite=suite)
        self.history.append(report)
        return report

    def dataset_stats(self, examples: Sequence[Example]) -> Dict[str, Any]:
        return dataset_stats(examples)

    def compare(self, a: RunReport, b: RunReport) -> Dict[str, Any]:
        return compare_reports(a, b)

    def leaderboard(self) -> Dict[str, Any]:
        entries = rank_reports(self.history)
        return {"entries": [e.to_dict() for e in entries],
                "markdown": leaderboard_markdown(entries)}

    def report_markdown(self, report: RunReport) -> str:
        return to_markdown(report)


def _json_response(start_response: Callable, status: str, payload: Dict[str, Any]):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    start_response(status, [("Content-Type", "application/json; charset=utf-8"),
                            ("Content-Length", str(len(body)))])
    return [body]


def create_wsgi_app(api: Optional[EvaluationAPI] = None) -> Callable:
    """Return a WSGI callable; serve with wsgiref.simple_server or any WSGI host."""
    active = api or EvaluationAPI()

    def app(environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/")
        try:
            if method == "GET" and path == "/health":
                return _json_response(start_response, "200 OK", active.health())
            if method == "GET" and path == "/suites":
                return _json_response(start_response, "200 OK", active.suites())
            if method == "GET" and path == "/metrics":
                return _json_response(start_response, "200 OK",
                                      {"metrics": sorted(METRICS)})
            if method == "GET" and path == "/leaderboard":
                return _json_response(start_response, "200 OK", active.leaderboard())
            if method == "POST":
                length = int(environ.get("CONTENT_LENGTH") or 0)
                raw = environ["wsgi.input"].read(length) if length else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError as exc:
                    raise ValidationError(f"invalid JSON body: {exc}") from exc
                if path == "/score":
                    require_fields(data, ["prediction", "reference"])
                    return _json_response(start_response, "200 OK", {
                        "scores": active.score(str(data["prediction"]),
                                               str(data["reference"]),
                                               data.get("metrics"))})
                if path == "/normalize":
                    require_fields(data, ["text"])
                    return _json_response(start_response, "200 OK",
                                          active.normalize(str(data["text"])))
                if path == "/safety":
                    require_fields(data, ["text"])
                    return _json_response(start_response, "200 OK",
                                          active.safety(str(data["text"]),
                                                        str(data.get("source", ""))))
                if path == "/evaluate":
                    report = active.evaluate_suite(
                        str(data.get("provider", "rule-based")),
                        str(data.get("suite", "builtin")))
                    summary = report.to_dict()
                    summary.pop("results", None)
                    return _json_response(start_response, "200 OK", summary)
            return _json_response(start_response, "404 Not Found",
                                  {"error": f"no route for {method} {path}"})
        except EvalError as exc:
            return _json_response(start_response, "400 Bad Request",
                                  {"error": str(exc)})
        except Exception as exc:  # never leak a stack trace over HTTP
            return _json_response(start_response, "500 Internal Server Error",
                                  {"error": f"{type(exc).__name__}: {exc}"})

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:  # pragma: no cover
    from wsgiref.simple_server import make_server
    with make_server(host, port, create_wsgi_app()) as server:
        print(f"Arabic LLM Evaluation API on http://{host}:{port}")
        server.serve_forever()
