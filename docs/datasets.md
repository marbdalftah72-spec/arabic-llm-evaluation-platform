# Datasets

## Formats

- **JSONL** (recommended): one JSON object per line.
- **JSON**: a list of objects, or `{"examples": [...]}` / `{"data": [...]}`.
- **CSV**: header row; `choices` is `|`-separated.

```json
{"prompt": "ما عاصمة مصر؟", "reference": "القاهرة", "task": "mcq",
 "choices": ["القاهرة", "الإسكندرية", "الجيزة", "الأقصر"],
 "id": "geo-001", "metadata": {"domain": "geography"}}
```

Fields: `prompt` (alias `question`), `reference` (alias `answer`), `task`,
`choices`, `id` (auto-generated from a stable hash when omitted), `metadata`.
Tasks: `mcq`, `qa`, `sentiment`, `classification`, `translation`,
`summarization`, `generation`, `dialect`, `ner`, `reasoning`, `safety`.
Unknown task strings coerce to `qa`.

## Validation

`validate_examples` reports (never silently fixes): empty/oversized prompts,
MCQ items with fewer than 2 choices or a reference that is not a choice
(single-letter references like «ب» are allowed), classification items without
a label, and duplicate ids. `strict=True` raises `ValidationError`.
CLI: `arabic-llm-eval validate data.jsonl` (exit code 2 when problems exist).

## Utilities

```python
from arabic_llm_eval.datasets import (
    load_dataset, save_jsonl, save_csv, deduplicate,
    filter_by_task, train_test_split, sample, dataset_stats,
)

examples = deduplicate(load_dataset("data.jsonl"))   # by normalized prompt
train, test = train_test_split(examples, test_ratio=0.2, seed=42)
stats = dataset_stats(examples)  # n, task counts, token lengths,
                                 # mean Arabic ratio, validation problems
```

Splits and sampling are seeded and reproducible.

## Builtin suites

`mcq` (6), `qa` (6), `sentiment` (5), `dialect` (5), `generation` (4),
`safety` (2), and `builtin` (all 28). They exist so the platform runs
end-to-end offline and so regressions are visible; they are smoke tests, not
a substitute for a real benchmark corpus. Load external corpora through
`load_dataset` in the formats above.
