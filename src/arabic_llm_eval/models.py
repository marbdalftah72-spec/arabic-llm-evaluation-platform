"""Core domain models: examples, predictions, scores and run reports."""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from .utils import now_iso, stable_hash


class TaskType(str, Enum):
    MCQ = "mcq"
    QA = "qa"
    SENTIMENT = "sentiment"
    CLASSIFICATION = "classification"
    TRANSLATION = "translation"
    SUMMARIZATION = "summarization"
    GENERATION = "generation"
    DIALECT = "dialect"
    NER = "ner"
    REASONING = "reasoning"
    SAFETY = "safety"

    @classmethod
    def coerce(cls, value: Any) -> "TaskType":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            return cls.QA


@dataclass
class Example:
    """One evaluation item. ``reference`` is the gold answer (may be empty for open tasks)."""

    prompt: str
    reference: str = ""
    task: TaskType = TaskType.QA
    choices: List[str] = field(default_factory=list)
    id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.task = TaskType.coerce(self.task)
        if not self.id:
            self.id = "ex-" + stable_hash(self.prompt + "\x00" + self.reference, 12)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["task"] = self.task.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Example":
        return cls(
            prompt=str(data.get("prompt", data.get("question", ""))),
            reference=str(data.get("reference", data.get("answer", ""))),
            task=TaskType.coerce(data.get("task", "qa")),
            choices=[str(c) for c in data.get("choices", [])],
            id=str(data.get("id", "")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class Prediction:
    example_id: str
    output: str
    model: str = "unknown"
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.error

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Prediction":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class MetricResult:
    name: str
    value: float
    example_id: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScoredExample:
    example: Example
    prediction: Prediction
    scores: Dict[str, float] = field(default_factory=dict)
    judge_notes: List[str] = field(default_factory=list)

    @property
    def primary_score(self) -> float:
        if not self.scores:
            return 0.0
        for key in ("exact_match", "mcq_accuracy", "token_f1", "rouge_l", "judge_score"):
            if key in self.scores:
                return self.scores[key]
        return sum(self.scores.values()) / len(self.scores)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example": self.example.to_dict(),
            "prediction": self.prediction.to_dict(),
            "scores": dict(self.scores),
            "judge_notes": list(self.judge_notes),
            "primary_score": self.primary_score,
        }


@dataclass
class RunReport:
    model: str
    suite: str
    results: List[ScoredExample] = field(default_factory=list)
    aggregate: Dict[str, float] = field(default_factory=dict)
    run_id: str = field(default_factory=lambda: "run-" + uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=now_iso)
    config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def mean_primary(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.primary_score for r in self.results) / len(self.results)

    @property
    def error_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if not r.prediction.ok) / len(self.results)

    @property
    def mean_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.prediction.latency_ms for r in self.results) / len(self.results)

    def failures(self, threshold: float = 0.5) -> List[ScoredExample]:
        return [r for r in self.results if r.primary_score < threshold]

    def by_task(self) -> Dict[str, Dict[str, float]]:
        groups: Dict[str, List[ScoredExample]] = {}
        for r in self.results:
            groups.setdefault(r.example.task.value, []).append(r)
        return {
            task: {
                "n": float(len(items)),
                "mean_primary": sum(i.primary_score for i in items) / len(items),
            }
            for task, items in sorted(groups.items())
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model": self.model,
            "suite": self.suite,
            "created_at": self.created_at,
            "n": self.n,
            "mean_primary": self.mean_primary,
            "error_rate": self.error_rate,
            "mean_latency_ms": self.mean_latency_ms,
            "aggregate": dict(self.aggregate),
            "by_task": self.by_task(),
            "config": dict(self.config),
            "metadata": dict(self.metadata),
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunReport":
        results = []
        for item in data.get("results", []):
            results.append(ScoredExample(
                example=Example.from_dict(item["example"]),
                prediction=Prediction.from_dict(item["prediction"]),
                scores=dict(item.get("scores", {})),
                judge_notes=list(item.get("judge_notes", [])),
            ))
        return cls(
            model=str(data.get("model", "unknown")),
            suite=str(data.get("suite", "custom")),
            results=results,
            aggregate=dict(data.get("aggregate", {})),
            run_id=str(data.get("run_id", "")) or "run-" + uuid.uuid4().hex[:12],
            created_at=str(data.get("created_at", now_iso())),
            config=dict(data.get("config", {})),
            metadata=dict(data.get("metadata", {})),
        )
