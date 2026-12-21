# Arabic LLM Evaluation Platform

**أداة تقييم النماذج اللغوية العربية** — a dependency-free toolkit for
benchmarking Arabic large language models: normalization-aware metrics, builtin
Arabic suites, heuristic and rubric judges, safety signals, persistence,
RTL reporting, leaderboards with Elo, a CLI, and a JSON API.

Everything runs on the **Python standard library only** (Python ≥ 3.9). No
downloads, no API keys, no third-party packages — clone it and it works offline.

## Why Arabic-specific?

Generic evaluators silently mis-score Arabic. The same correct answer appears as
«القاهرة / القاهره», «إسلام / اسلام», «على / علي», with or without diacritics
(تشكيل), tatweel (ـ), or Arabic-Indic digits (١٩٦٩ vs 1969). This toolkit
normalizes orthography before scoring, extracts MCQ answers written as Arabic
letters (أ ب ج د) or choice text, detects dialect signals (Egyptian, Levantine,
Gulf, Maghrebi, Iraqi, MSA), and checks that output is actually Arabic.

## Quickstart

```bash
git clone <this-repo>
cd arabic-llm-evaluation-platform

# Run the builtin Arabic suite against the transparent rule-based baseline
PYTHONPATH=src python3 -m arabic_llm_eval demo

# Evaluate a provider and write an RTL HTML report
PYTHONPATH=src python3 -m arabic_llm_eval eval \
  --provider rule-based --suite builtin --judge --out report.html

# Evaluate on your own dataset (JSONL / JSON / CSV)
PYTHONPATH=src python3 -m arabic_llm_eval eval \
  --provider oracle --dataset data/sample.jsonl --format json

# Score one pair, normalize text, validate a dataset, rank providers
PYTHONPATH=src python3 -m arabic_llm_eval score --prediction "القاهره" --reference "القاهرة"
PYTHONPATH=src python3 -m arabic_llm_eval normalize "إِنَّ الْعِلْمَ نُورٌ"
PYTHONPATH=src python3 -m arabic_llm_eval validate data/sample.jsonl
PYTHONPATH=src python3 -m arabic_llm_eval leaderboard --providers oracle,rule-based,echo

# Serve the JSON API
PYTHONPATH=src python3 -m arabic_llm_eval serve --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/evaluate -d '{"provider":"rule-based","suite":"builtin"}'
```

Or install it properly:

```bash
pip install .
arabic-llm-eval demo
```

## Python API

```python
from arabic_llm_eval import (
    CallableProvider, EvalConfig, Example, Evaluator, TaskType, to_markdown,
)

def my_model(example: Example) -> str:
    ...  # call your real model here

examples = [
    Example("ما عاصمة مصر؟", "القاهرة", TaskType.QA),
    Example("هذا الفيلم رائع", "إيجابي", TaskType.SENTIMENT),
]
report = Evaluator(EvalConfig(use_judge=True)).run(
    CallableProvider(my_model, name="my-model"), examples, suite="demo")

print(report.mean_primary, report.aggregate)
print(to_markdown(report))
```

See [`examples/quickstart.py`](examples/quickstart.py) and
[`examples/custom_provider.py`](examples/custom_provider.py).

## What is inside

| Subsystem | Module | Highlights |
|---|---|---|
| Arabic text | `arabic_text` | diacritic stripping, alef/teh/ya folding, digit unification, tokenization, dialect detection, repetition signals |
| Metrics | `metrics` | normalized exact/contains, token F1, ROUGE-1/2/L, BLEU, chrF, edit similarity, MCQ extraction, numeric match, classification P/R/F1 + confusion matrix |
| Datasets | `datasets` | JSONL/JSON/CSV load & save, validation, dedup, deterministic split/sample, statistics |
| Prompts | `prompts` | strict templates, Arabic MCQ formatting (أ ب ج د), few-shot, chat messages, per-task system prompts |
| Judges | `judges` | weighted rubrics, heuristic judge (relevance/correctness/fluency/safety), rule judge, external-model judge adapter, pairwise |
| Safety | `safety` | PII detection/redaction, refusal detection (AR/EN), profanity, grounding vs source, degeneration, composite quality |
| Providers | `providers` | echo, mock, oracle (ceiling), rule-based Arabic baseline, any callable, chat-completions HTTP via `urllib` |
| Runner | `runners` | batching, retries, provider errors as data, latency, aggregate + bootstrap 95% CI |
| Statistics | `statistics` | describe, percentile, seeded bootstrap CI, paired comparison, Cohen's d |
| Storage | `storage` | JSON file store and SQLite store (indexed model/suite/score queries) |
| Reporting | `reporting` | Markdown, RTL HTML, JSON, CSV, paired run comparison |
| Leaderboard | `leaderboard` | ranking, Elo ratings from per-example outcomes, win-rate matrix |
| Suites | `suites` | builtin MCQ / QA / sentiment / dialect / generation / safety suites (28 examples) |
| Config | `config` | dataclass config with JSON file + `ARABIC_EVAL_*` env overrides, strict validation |
| API | `api` | `EvaluationAPI` facade + stdlib WSGI JSON app (`/health`, `/suites`, `/score`, `/normalize`, `/safety`, `/evaluate`, `/leaderboard`) |
| CLI | `cli` | `demo`, `eval`, `score`, `normalize`, `validate`, `leaderboard`, `suites`, `metrics`, `serve` |

Plus `models`, `validation`, `errors`, and `utils` — 22 Python modules in total.

## Dataset format

One JSON object per line (`.jsonl`); `.json` (list) and `.csv` also work.
CSV choices are `|`-separated.

```json
{"prompt": "ما عاصمة مصر؟", "reference": "القاهرة", "task": "mcq",
 "choices": ["القاهرة", "الإسكندرية", "الجيزة", "الأقصر"]}
{"prompt": "هذا المنتج ممتاز", "reference": "إيجابي", "task": "sentiment"}
```

Tasks: `mcq`, `qa`, `sentiment`, `classification`, `translation`,
`summarization`, `generation`, `dialect`, `ner`, `reasoning`, `safety`.
`question`/`answer` are accepted as aliases for `prompt`/`reference`.

## Metrics

All metrics normalize Arabic first (see [docs/metrics.md](docs/metrics.md)).
Defaults: `exact_match`, `contains`, `token_f1`, `rouge_l`, `chrf`, plus
`mcq_accuracy` automatically for MCQ items and `judge_score` when the judge
is enabled. Configure via `EvalConfig(metrics=[...])` or a JSON config file.

## Baselines you must beat

- **echo** — returns the prompt; the floor.
- **rule-based** — transparent lexicon/signal baseline (sentiment, dialect,
  keyword MCQ, extractive summary); any real model should clear it easily.
- **oracle** — returns the reference; the ceiling and a pipeline sanity check
  (must score 1.0).

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

78 tests covering text processing, metrics, datasets, config, prompts,
judges, safety, providers, the runner, statistics, reporting, storage,
leaderboard/Elo, the API facade, the WSGI app, and the CLI. Fully offline.

## Documentation

- [docs/architecture.md](docs/architecture.md) — subsystem map and data flow
- [docs/metrics.md](docs/metrics.md) — every metric, normalization rules, caveats
- [docs/datasets.md](docs/datasets.md) — formats, validation, splitting
- [docs/api.md](docs/api.md) — facade + HTTP endpoints
- [docs/cli.md](docs/cli.md) — command reference
- [docs/extending.md](docs/extending.md) — custom providers, judges, metrics, suites

## Project layout

```
src/arabic_llm_eval/   22 modules (see table above)
tests/                 7 test files, 78 tests
docs/                  architecture, metrics, datasets, api, cli, extending
examples/              quickstart.py, custom_provider.py
data/sample.jsonl      5-example sample dataset
```

## Author

Ammar Abdel Fattah (عمار عبد الفتاح) — AI Engineer

## License

MIT — see [LICENSE](LICENSE).


## 🖼️ Project Snapshot

<p align="center"><img src="https://capsule-render.vercel.app/api?type=waving&color=0:11998e,100:38ef7d&height=160&section=header&text=Arabic%20LLM%20Evaluation&fontSize=36&fontColor=ffffff&animation=fadeIn" alt="Arabic LLM Evaluation cover" width="100%"/></p>

<p align="center"><a href="https://github.com/marbdalftah72-spec/arabic-llm-evaluation-platform"><img src="https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=arabic-llm-evaluation-platform&theme=tokyonight&hide_border=true" alt="Arabic LLM Evaluation card"/></a></p>

<p align="center"><a href="https://marbdalftah72-spec.github.io/portfolio/">🌐 Portfolio</a> · <a href="https://github.com/marbdalftah72-spec">GitHub Profile</a></p>
