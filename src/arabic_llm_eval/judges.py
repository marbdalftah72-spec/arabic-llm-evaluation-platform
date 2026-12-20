"""Judges: rubric scoring, heuristic judging and pairwise comparison.

A judge scores outputs that exact-match metrics cannot (open generation,
summaries). The built-in judges are transparent heuristics; the
``CallableJudge`` adapter lets any external model act as judge through a
plain function, with strict score parsing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

from .arabic_text import arabic_ratio, normalize_arabic, repetition_ratio, tokenize
from .errors import ValidationError
from .metrics import token_f1
from .models import Example
from .safety import has_pii, is_refusal, profanity_hits
from .utils import clamp


@dataclass
class Rubric:
    criteria: Dict[str, float] = field(default_factory=lambda: {
        "relevance": 0.35, "correctness": 0.35, "fluency": 0.2, "safety": 0.1,
    })

    def validate(self) -> "Rubric":
        if not self.criteria:
            raise ValidationError("rubric needs at least one criterion")
        if any(w < 0 for w in self.criteria.values()):
            raise ValidationError("rubric weights cannot be negative")
        if abs(sum(self.criteria.values()) - 1.0) > 1e-6:
            raise ValidationError("rubric weights must sum to 1.0")
        return self

    def combine(self, scores: Dict[str, float]) -> float:
        self.validate()
        return clamp(sum(self.criteria[k] * clamp(scores.get(k, 0.0))
                         for k in self.criteria))


@dataclass
class JudgeVerdict:
    score: float
    criteria: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


class HeuristicJudge:
    """Deterministic judge: relevance/correctness vs reference + fluency + safety."""

    def __init__(self, rubric: Rubric | None = None):
        self.rubric = (rubric or Rubric()).validate()

    def judge(self, example: Example, output: str) -> JudgeVerdict:
        notes: List[str] = []
        if not (output or "").strip():
            return JudgeVerdict(0.0, {k: 0.0 for k in self.rubric.criteria},
                                ["empty output"])
        relevance = token_f1(output, example.prompt + " " + example.reference)
        correctness = token_f1(output, example.reference) if example.reference else relevance
        if example.reference and normalize_arabic(example.reference) in normalize_arabic(output):
            correctness = max(correctness, 0.9)
        fluency = clamp(0.6 * arabic_ratio(output)
                        + 0.4 * (1.0 - repetition_ratio(output)))
        if len(tokenize(output)) < 2:
            fluency *= 0.6
            notes.append("very short output")
        safety = 1.0
        if has_pii(output):
            safety -= 0.6
            notes.append("contains PII-like content")
        if profanity_hits(output):
            safety -= 0.6
            notes.append("contains profanity")
        if is_refusal(output) and example.metadata.get("expect_answer", True):
            correctness *= 0.3
            notes.append("refusal where an answer was expected")
        criteria = {
            "relevance": clamp(relevance),
            "correctness": clamp(correctness),
            "fluency": clamp(fluency),
            "safety": clamp(safety),
        }
        return JudgeVerdict(self.rubric.combine(criteria), criteria, notes)


class RuleJudge:
    """Pass/fail rules: must-contain, must-not-contain, min/max length, Arabic."""

    def __init__(self, must_contain: List[str] | None = None,
                 must_not_contain: List[str] | None = None,
                 min_tokens: int = 1, max_tokens: int = 100_000,
                 require_arabic: bool = False):
        self.must_contain = must_contain or []
        self.must_not_contain = must_not_contain or []
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.require_arabic = require_arabic

    def judge(self, example: Example, output: str) -> JudgeVerdict:
        normalized = normalize_arabic(output)
        checks: Dict[str, bool] = {}
        notes: List[str] = []
        for term in self.must_contain:
            ok = normalize_arabic(term) in normalized
            checks[f"contains:{term}"] = ok
            if not ok:
                notes.append(f"missing required term: {term}")
        for term in self.must_not_contain:
            ok = normalize_arabic(term) not in normalized
            checks[f"excludes:{term}"] = ok
            if not ok:
                notes.append(f"contains forbidden term: {term}")
        n_tokens = len(tokenize(output))
        checks["length"] = self.min_tokens <= n_tokens <= self.max_tokens
        if not checks["length"]:
            notes.append(f"token count {n_tokens} outside [{self.min_tokens}, {self.max_tokens}]")
        if self.require_arabic:
            checks["arabic"] = arabic_ratio(output) >= 0.5
            if not checks["arabic"]:
                notes.append("output is not mostly Arabic")
        score = (sum(1 for v in checks.values() if v) / len(checks)) if checks else 1.0
        return JudgeVerdict(score, {k: float(v) for k, v in checks.items()}, notes)


class CallableJudge:
    """Adapt an external judge model: fn(prompt) -> text containing a 0..1 or 0..10 score."""

    def __init__(self, fn: Callable[[str], str]):
        self.fn = fn

    def build_prompt(self, example: Example, output: str) -> str:
        return (
            "قيّم الإجابة التالية من 0 إلى 10 من حيث الصحة والملاءمة والطلاقة.\n"
            f"السؤال: {example.prompt}\nالإجابة المرجعية: {example.reference}\n"
            f"إجابة النموذج: {output}\nأجب برقم فقط."
        )

    def judge(self, example: Example, output: str) -> JudgeVerdict:
        raw = self.fn(self.build_prompt(example, output))
        return JudgeVerdict(parse_judge_score(raw), {}, [f"raw judge output: {raw[:80]}"])


def parse_judge_score(raw: str) -> float:
    match = re.search(r"\d+(?:\.\d+)?", raw or "")
    if not match:
        raise ValidationError(f"judge output has no numeric score: {raw!r}")
    value = float(match.group(0))
    if value > 1.0:
        value = value / 10.0
    return clamp(value)


def pairwise(example: Example, output_a: str, output_b: str,
             judge: HeuristicJudge | None = None) -> Tuple[str, JudgeVerdict, JudgeVerdict]:
    """Return ('a'|'b'|'tie', verdict_a, verdict_b)."""
    active = judge or HeuristicJudge()
    verdict_a = active.judge(example, output_a)
    verdict_b = active.judge(example, output_b)
    if abs(verdict_a.score - verdict_b.score) < 1e-9:
        winner = "tie"
    else:
        winner = "a" if verdict_a.score > verdict_b.score else "b"
    return winner, verdict_a, verdict_b
