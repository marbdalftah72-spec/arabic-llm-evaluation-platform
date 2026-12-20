# Architecture

## Data flow

```
Dataset (JSONL/JSON/CSV or builtin suite)
        │  datasets.load_dataset / suites.get_suite
        ▼
   list[Example] ──validate──► validation.validate_examples
        │
        ▼
   Evaluator.run(provider, examples)
        │  prompts.build_prompt / chat_messages   (for HTTP providers)
        │  provider.generate(example)             (echo/mock/oracle/rule-based/
        │                                          callable/HTTP, with retries)
        ▼
   list[Prediction]  (errors captured as data, latency recorded)
        │
        ▼
   scoring: metrics.score_pair (+ mcq_accuracy for MCQ)
            judges.HeuristicJudge (optional)
            safety.safety_report (flags as notes)
        │
        ▼
   RunReport ──► reporting (Markdown / RTL HTML / JSON / CSV)
             ──► storage (JsonStore / SqliteStore)
             ──► leaderboard (rank, Elo, win-rate matrix)
             ──► reporting.compare_reports (paired A/B)
```

## Design rules

1. **Stdlib only.** Every subsystem is implementable and testable offline.
   The HTTP provider uses `urllib`; the API uses WSGI (`wsgiref`).
2. **Normalization before scoring.** All metrics route text through
   `arabic_text.normalize_arabic`, so orthographic variation never decides a
   benchmark.
3. **Provider failures are data.** A crashing/timing-out model produces a
   `Prediction` with `error` set and contributes to `error_rate`; a run never
   dies because one example failed. Retries are configurable.
4. **Determinism.** Splits, sampling and bootstrap CIs are seeded. Same input,
   same report (except run id, timestamp, latency).
5. **Typed errors.** `EvalError` subclasses (`ValidationError`,
   `DatasetError`, `ProviderError`, `MetricError`, `StorageError`,
   `ConfigError`, `NotFoundError`) cross every public boundary; the WSGI app
   maps them to HTTP 400 and never leaks stack traces.
6. **Reports are values.** `RunReport.to_dict()/from_dict()` round-trips
   losslessly, which is what both stores persist.

## Module map

| Layer | Modules |
|---|---|
| Foundations | `errors`, `utils`, `models`, `validation`, `config` |
| Language | `arabic_text`, `prompts` |
| Scoring | `metrics`, `judges`, `safety`, `statistics` |
| Execution | `providers`, `datasets`, `suites`, `runners` |
| Output | `reporting`, `storage`, `leaderboard` |
| Interfaces | `api` (facade + WSGI), `cli`, `__main__` |
