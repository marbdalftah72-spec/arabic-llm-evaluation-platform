"""Input validation shared by datasets, config, API and CLI."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .errors import ValidationError
from .models import Example, Prediction, TaskType

MAX_PROMPT_CHARS = 100_000


def validate_example(example: Example) -> List[str]:
    problems: List[str] = []
    if not example.prompt or not example.prompt.strip():
        problems.append(f"{example.id}: prompt is empty")
    if len(example.prompt) > MAX_PROMPT_CHARS:
        problems.append(f"{example.id}: prompt exceeds {MAX_PROMPT_CHARS} chars")
    if example.task == TaskType.MCQ:
        if len(example.choices) < 2:
            problems.append(f"{example.id}: mcq needs at least 2 choices")
        if example.reference and example.choices and example.reference not in example.choices:
            # allow letter references like "ب"
            if len(example.reference.strip()) > 1:
                problems.append(f"{example.id}: mcq reference is not one of the choices")
    if example.task in (TaskType.SENTIMENT, TaskType.CLASSIFICATION, TaskType.DIALECT) \
            and not example.reference:
        problems.append(f"{example.id}: classification task needs a reference label")
    return problems


def validate_examples(examples: Sequence[Example], *, strict: bool = False) -> List[str]:
    problems: List[str] = []
    seen_ids = set()
    for example in examples:
        problems.extend(validate_example(example))
        if example.id in seen_ids:
            problems.append(f"{example.id}: duplicate example id")
        seen_ids.add(example.id)
    if strict and problems:
        raise ValidationError("; ".join(problems))
    return problems


def validate_prediction(prediction: Prediction) -> List[str]:
    problems = []
    if not prediction.example_id:
        problems.append("prediction missing example_id")
    if prediction.latency_ms < 0:
        problems.append("latency_ms cannot be negative")
    if prediction.prompt_tokens < 0 or prediction.completion_tokens < 0:
        problems.append("token counts cannot be negative")
    return problems


def validate_record_dict(data: Any) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValidationError(f"record must be an object, got {type(data).__name__}")
    if "prompt" not in data and "question" not in data:
        raise ValidationError("record needs a 'prompt' (or 'question') field")
    return data


def require_fields(data: Dict[str, Any], fields: Sequence[str]) -> None:
    missing = [f for f in fields if f not in data or data[f] in (None, "")]
    if missing:
        raise ValidationError(f"missing required field(s): {', '.join(missing)}")
