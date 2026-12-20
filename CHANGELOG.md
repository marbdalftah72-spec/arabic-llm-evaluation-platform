# Changelog

## 1.0.0

- Initial release: 22-module stdlib-only Arabic LLM evaluation platform.
- Arabic normalization (diacritics, alef/teh/ya, digits), dialect signals.
- Metrics: exact/contains, token F1, ROUGE, BLEU, chrF, edit similarity,
  MCQ extraction, numeric match, classification report/confusion matrix.
- Builtin suites (MCQ, QA, sentiment, dialect, generation, safety).
- Providers: echo, mock, oracle, rule-based Arabic baseline, callable, HTTP.
- Heuristic/rubric/rule/external judges; safety signals (PII, refusal,
  profanity, grounding, degeneration).
- Runner with retries, latency, bootstrap CIs; JSON + SQLite stores.
- Markdown/RTL-HTML/JSON/CSV reporting, paired comparison, leaderboard + Elo.
- CLI and WSGI JSON API; 78 offline tests.
