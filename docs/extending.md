# Extending the platform

## Custom provider (any model)

A provider is anything with `generate(example) -> str` and a `name`.

```python
from arabic_llm_eval import CallableProvider, Evaluator, get_suite

def call_my_model(example):
    return my_client.chat(example.prompt)   # your code here

report = Evaluator().run(
    CallableProvider(call_my_model, name="my-model-v2"),
    get_suite("builtin"), suite="builtin")
```

For chat-completions-style HTTP endpoints there is a ready-made provider
(credentials are passed in by you and never stored or logged):

```python
from arabic_llm_eval import HTTPProvider
provider = HTTPProvider("https://api.example.com/v1", "model-name",
                        api_key="...", temperature=0.0, max_tokens=512)
```

Register a provider for CLI/API use by adding it to
`providers.PROVIDER_REGISTRY`.

## Custom metric

```python
from arabic_llm_eval import metrics
metrics.METRICS["my_metric"] = lambda pred, ref: 1.0 if pred == ref else 0.0
```

Then reference it in `EvalConfig(metrics=["my_metric", "token_f1"])`.
Metric functions take `(prediction, reference)` strings and return a float,
conventionally in [0, 1]. Normalize with `arabic_text.normalize_arabic`
unless raw form is the point.

## Custom judge

- `Rubric({"correctness": 0.6, "fluency": 0.4})` reweights the heuristic judge.
- `RuleJudge(must_contain=[...], must_not_contain=[...], require_arabic=True)`
  for hard constraints.
- `CallableJudge(fn)` where `fn(prompt) -> str` calls a judge model; the
  prompt is Arabic and the reply must contain a 0–1 or 0–10 score.

## Custom suite

Suites are just `list[Example]`. Build them in code, or load a dataset file
(see datasets.md) and pass it to `Evaluator.run(..., suite="my-suite")`.
To make a suite addressable by name, add it to `suites.SUITES`.

## Persistence & comparison workflow

```python
from arabic_llm_eval import SqliteStore, compare_reports
from arabic_llm_eval.reporting import comparison_markdown

with SqliteStore("runs.db") as store:
    store.save(report_v1); store.save(report_v2)
    print(store.best_run("builtin"))
print(comparison_markdown(compare_reports(report_v2, report_v1)))
```

## Configuration

`EvalConfig` fields: model, suite, metrics, batch_size, max_retries,
timeout_s, temperature, max_tokens, seed, use_judge, judge_weight,
failure_threshold, system_prompt, output_dir. Load from JSON
(`EvalConfig.from_json_file`) or environment (`ARABIC_EVAL_BATCH_SIZE=8`,
`ARABIC_EVAL_METRICS=token_f1,chrf`, ...). Unknown keys and out-of-range
values raise `ConfigError`.
