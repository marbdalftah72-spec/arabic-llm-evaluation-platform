# API

## In-process facade

```python
from arabic_llm_eval import EvaluationAPI

api = EvaluationAPI()
api.health()                       # status, version, suites, metrics
api.suites()                       # [{"name": "builtin", "n": 28}, ...]
api.score("القاهره", "القاهرة")     # {"exact_match": 1.0, ...}
api.normalize("إِنَّ الْعِلْمَ")    # normalized text, arabic_ratio, dialect
api.safety("نص ما", source="...")  # PII / refusal / flags / grounding
report = api.evaluate_suite("rule-based", "builtin")
api.leaderboard()                  # ranked entries + Markdown, over history
api.compare(report_a, report_b)    # paired comparison dict
api.report_markdown(report)
```

## HTTP (WSGI, stdlib only)

```bash
PYTHONPATH=src python3 -m arabic_llm_eval serve --host 127.0.0.1 --port 8000
```

| Route | Body | Response |
|---|---|---|
| `GET /health` | — | status, version, suites, metrics |
| `GET /suites` | — | suite names with example counts |
| `GET /metrics` | — | metric names |
| `GET /leaderboard` | — | ranked runs evaluated through this process |
| `POST /score` | `{"prediction", "reference", "metrics"?}` | `{"scores": {...}}` |
| `POST /normalize` | `{"text"}` | normalized text, ratio, dialect scores |
| `POST /safety` | `{"text", "source"?}` | safety report |
| `POST /evaluate` | `{"provider"?, "suite"?}` | run summary (no per-example results) |

Errors: platform `EvalError`s → `400 {"error": ...}`; unknown routes → 404;
unexpected failures → 500 without stack traces. The app is a plain WSGI
callable (`create_wsgi_app()`), so it mounts under any WSGI server; the
bundled server is `wsgiref.simple_server` for local use.

Providers available over HTTP are the registered offline ones (`echo`,
`mock`, `oracle`, `rule-based`). To evaluate a real model, use
`CallableProvider`/`HTTPProvider` in-process (see extending.md) — credentials
never travel through this API.
