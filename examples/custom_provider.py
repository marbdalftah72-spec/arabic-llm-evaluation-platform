"""Plug any model in as a plain function, persist the run, compare runs.

    PYTHONPATH=src python3 examples/custom_provider.py
"""
import tempfile
from pathlib import Path

from arabic_llm_eval import (
    CallableProvider, EvalConfig, Example, Evaluator, SqliteStore, TaskType,
    compare_reports,
)


def my_model(example: Example) -> str:
    """Replace this body with a call to your real model."""
    answers = {"مصر": "القاهرة", "السعودية": "الرياض"}
    for key, value in answers.items():
        if key in example.prompt:
            return value
    return "لا أعرف"


def main() -> None:
    examples = [
        Example("ما عاصمة مصر؟", "القاهرة", TaskType.QA),
        Example("ما عاصمة السعودية؟", "الرياض", TaskType.QA),
        Example("ما عاصمة فرنسا؟", "باريس", TaskType.QA),
    ]
    config = EvalConfig(use_judge=True)
    provider = CallableProvider(my_model, name="my-model-v1")
    report = Evaluator(config).run(provider, examples, suite="capitals")
    print(f"mean_primary={report.mean_primary:.3f} aggregate={report.aggregate}")

    with tempfile.TemporaryDirectory() as tmp:
        store = SqliteStore(Path(tmp) / "runs.db")
        store.save(report)
        loaded = store.load(report.run_id)
        print("reloaded:", loaded.run_id, loaded.mean_primary)
        print(compare_reports(report, loaded)["winner"])


if __name__ == "__main__":
    main()
