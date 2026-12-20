"""Dataset IO (JSONL / JSON / CSV), splitting, deduplication and statistics."""
from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

from .arabic_text import arabic_ratio, normalize_arabic, tokenize
from .errors import DatasetError
from .models import Example, TaskType
from .statistics import describe
from .validation import validate_examples, validate_record_dict

PathLike = Union[str, Path]


def load_jsonl(path: PathLike) -> List[Example]:
    examples: List[Example] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        examples.append(Example.from_dict(validate_record_dict(record)))
    return examples


def load_json(path: PathLike) -> List[Example]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    if isinstance(data, dict):
        data = data.get("examples", data.get("data", []))
    if not isinstance(data, list):
        raise DatasetError("JSON dataset must be a list of records")
    return [Example.from_dict(validate_record_dict(r)) for r in data]


def load_csv(path: PathLike) -> List[Example]:
    try:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    examples = []
    for row in rows:
        record = dict(row)
        if record.get("choices"):
            record["choices"] = [c.strip() for c in str(record["choices"]).split("|")]
        examples.append(Example.from_dict(validate_record_dict(record)))
    return examples


def load_dataset(path: PathLike) -> List[Example]:
    suffix = Path(path).suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl(path)
    if suffix == ".json":
        return load_json(path)
    if suffix == ".csv":
        return load_csv(path)
    raise DatasetError(f"unsupported dataset format: {suffix or '(none)'} — use .jsonl/.json/.csv")


def save_jsonl(examples: Sequence[Example], path: PathLike) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_dict(), ensure_ascii=False) + "\n")
    return target


def save_csv(examples: Sequence[Example], path: PathLike) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "task", "prompt", "reference", "choices"])
        for e in examples:
            writer.writerow([e.id, e.task.value, e.prompt, e.reference, "|".join(e.choices)])
    return target


def deduplicate(examples: Sequence[Example]) -> List[Example]:
    seen = set()
    out: List[Example] = []
    for example in examples:
        key = normalize_arabic(example.prompt)
        if key in seen:
            continue
        seen.add(key)
        out.append(example)
    return out


def filter_by_task(examples: Sequence[Example], task: Union[str, TaskType]) -> List[Example]:
    wanted = TaskType.coerce(task)
    return [e for e in examples if e.task == wanted]


def train_test_split(examples: Sequence[Example], test_ratio: float = 0.2,
                     seed: int = 42) -> Tuple[List[Example], List[Example]]:
    if not 0.0 < test_ratio < 1.0:
        raise DatasetError("test_ratio must be within (0, 1)")
    items = list(examples)
    random.Random(seed).shuffle(items)
    cut = int(len(items) * (1 - test_ratio))
    return items[:cut], items[cut:]


def sample(examples: Sequence[Example], n: int, seed: int = 42) -> List[Example]:
    items = list(examples)
    random.Random(seed).shuffle(items)
    return items[:max(0, n)]


def dataset_stats(examples: Sequence[Example]) -> Dict[str, object]:
    if not examples:
        return {"n": 0, "tasks": {}, "problems": []}
    prompt_lengths = [len(tokenize(e.prompt)) for e in examples]
    ref_lengths = [len(tokenize(e.reference)) for e in examples]
    return {
        "n": len(examples),
        "tasks": dict(Counter(e.task.value for e in examples)),
        "prompt_tokens": describe(prompt_lengths),
        "reference_tokens": describe(ref_lengths),
        "mean_arabic_ratio": sum(arabic_ratio(e.prompt) for e in examples) / len(examples),
        "with_choices": sum(1 for e in examples if e.choices),
        "problems": validate_examples(examples),
    }
