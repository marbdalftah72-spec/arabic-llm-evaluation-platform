"""Quickstart: evaluate the rule-based baseline and print a Markdown report.

Run from the project root:
    PYTHONPATH=src python3 examples/quickstart.py
"""
from arabic_llm_eval import EvaluationAPI, get_suite, to_markdown
from arabic_llm_eval.leaderboard import leaderboard_markdown, rank_reports


def main() -> None:
    api = EvaluationAPI()
    print("Suites:", api.suites())
    report = api.evaluate_suite("rule-based", "builtin")
    print(to_markdown(report))

    # Compare baselines on the same suite.
    reports = [api.evaluate_suite(name, "builtin")
               for name in ("echo", "oracle")]
    print(leaderboard_markdown(rank_reports([report, *reports])))
    print("Builtin examples:", len(get_suite("builtin")))


if __name__ == "__main__":
    main()
