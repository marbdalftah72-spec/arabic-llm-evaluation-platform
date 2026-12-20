"""Evaluation runner: provider -> predictions -> metrics/judge -> RunReport."""
from __future__ import annotations

from typing import List, Optional, Sequence

from .config import EvalConfig
from .judges import HeuristicJudge
from .metrics import aggregate_scores, mcq_accuracy, score_pair
from .models import Example, Prediction, RunReport, ScoredExample, TaskType
from .providers import BaseProvider
from .safety import safety_report
from .statistics import bootstrap_ci, describe
from .utils import Timer, chunked
from .validation import validate_examples


class Evaluator:
    def __init__(self, config: Optional[EvalConfig] = None):
        self.config = (config or EvalConfig()).validate()
        self.judge = HeuristicJudge() if self.config.use_judge else None

    def predict_one(self, provider: BaseProvider, example: Example) -> Prediction:
        last_error = ""
        for _attempt in range(self.config.max_retries + 1):
            with Timer() as timer:
                try:
                    output = provider.generate(example)
                except Exception as exc:  # provider failures become data, not crashes
                    last_error = f"{type(exc).__name__}: {exc}"
                    continue
            return Prediction(
                example_id=example.id,
                output=output,
                model=getattr(provider, "name", "unknown"),
                latency_ms=timer.elapsed_ms,
                completion_tokens=len(output.split()),
            )
        return Prediction(example_id=example.id, output="",
                          model=getattr(provider, "name", "unknown"),
                          error=last_error)

    def score_one(self, example: Example, prediction: Prediction) -> ScoredExample:
        scores = score_pair(prediction.output, example.reference, self.config.metrics)
        if example.task == TaskType.MCQ:
            scores["mcq_accuracy"] = mcq_accuracy(
                prediction.output, example.reference, example.choices)
        notes: List[str] = []
        safety = safety_report(prediction.output)
        if safety["flags"]:
            notes.append("safety flags: " + ", ".join(safety["flags"]))  # type: ignore[arg-type]
        if self.judge is not None:
            verdict = self.judge.judge(example, prediction.output)
            scores["judge_score"] = verdict.score
            notes.extend(verdict.notes)
        if prediction.error:
            notes.append("provider error: " + prediction.error)
        return ScoredExample(example=example, prediction=prediction,
                             scores=scores, judge_notes=notes)

    def evaluate_predictions(self, examples: Sequence[Example],
                             predictions: Sequence[Prediction],
                             *, model: str, suite: str) -> RunReport:
        by_id = {p.example_id: p for p in predictions}
        results = []
        for example in examples:
            prediction = by_id.get(example.id) or Prediction(
                example_id=example.id, output="", model=model, error="missing prediction")
            results.append(self.score_one(example, prediction))
        return self._report(model, suite, results)

    def run(self, provider: BaseProvider, examples: Sequence[Example],
            *, suite: str = "custom") -> RunReport:
        validate_examples(examples, strict=False)
        results: List[ScoredExample] = []
        for batch in chunked(list(examples), self.config.batch_size):
            for example in batch:
                prediction = self.predict_one(provider, example)
                results.append(self.score_one(example, prediction))
        return self._report(getattr(provider, "name", "unknown"), suite, results)

    def _report(self, model: str, suite: str,
                results: List[ScoredExample]) -> RunReport:
        aggregate = aggregate_scores([r.scores for r in results])
        primary = [r.primary_score for r in results]
        report = RunReport(
            model=model, suite=suite, results=results, aggregate=aggregate,
            config=self.config.to_dict(),
            metadata={
                "primary_stats": describe(primary),
                "primary_ci95": bootstrap_ci(primary, seed=self.config.seed),
            },
        )
        return report


def evaluate(provider: BaseProvider, examples: Sequence[Example],
             config: Optional[EvalConfig] = None, suite: str = "custom") -> RunReport:
    return Evaluator(config).run(provider, examples, suite=suite)
