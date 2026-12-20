import tempfile
import unittest
from pathlib import Path

from arabic_llm_eval.errors import NotFoundError
from arabic_llm_eval.leaderboard import (
    EloBoard, elo_update, expected_score, leaderboard_markdown, rank_reports,
    win_rate_matrix,
)
from arabic_llm_eval.providers import EchoProvider, OracleProvider, RuleBasedArabicProvider
from arabic_llm_eval.reporting import (
    compare_reports, comparison_markdown, to_csv, to_html, to_json,
    to_markdown, write_report,
)
from arabic_llm_eval.runners import evaluate
from arabic_llm_eval.statistics import (
    bootstrap_ci, cohens_d, describe, mean, median, paired_comparison,
    percentile, stdev,
)
from arabic_llm_eval.storage import JsonStore, SqliteStore
from arabic_llm_eval.suites import get_suite


def make_reports():
    examples = get_suite("builtin")
    return (evaluate(OracleProvider(), examples, suite="builtin"),
            evaluate(RuleBasedArabicProvider(), examples, suite="builtin"),
            evaluate(EchoProvider(), examples, suite="builtin"))


class TestStatistics(unittest.TestCase):
    def test_descriptive(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(mean(values), 2.5)
        self.assertEqual(median(values), 2.5)
        self.assertEqual(median([3.0]), 3.0)
        self.assertGreater(stdev(values), 0)
        self.assertEqual(stdev([1.0]), 0.0)
        self.assertEqual(percentile(values, 50), 2.5)
        stats = describe(values)
        self.assertEqual(stats["n"], 4.0)
        self.assertEqual(describe([])["mean"], 0.0)

    def test_bootstrap_ci_deterministic(self):
        a = bootstrap_ci([0.8, 0.9, 1.0, 0.7], seed=3)
        b = bootstrap_ci([0.8, 0.9, 1.0, 0.7], seed=3)
        self.assertEqual(a, b)
        self.assertLessEqual(a["low"], a["mean"])
        self.assertLessEqual(a["mean"], a["high"])
        self.assertEqual(bootstrap_ci([])["mean"], 0.0)

    def test_paired_and_cohens(self):
        result = paired_comparison([1, 0, 1], [0, 0, 1])
        self.assertEqual(result["wins_a"], 1.0)
        self.assertEqual(result["ties"], 2.0)
        with self.assertRaises(ValueError):
            paired_comparison([1], [1, 2])
        self.assertGreater(cohens_d([3, 4, 5], [1, 2, 3]), 0)


class TestReporting(unittest.TestCase):
    def test_markdown_html_json_csv(self):
        oracle, _, _ = make_reports()
        md = to_markdown(oracle)
        self.assertIn("oracle", md)
        self.assertIn("Aggregate metrics", md)
        html_doc = to_html(oracle)
        self.assertIn('dir="rtl"', html_doc)
        self.assertIn("oracle", html_doc)
        self.assertIn('"mean_primary"', to_json(oracle))
        csv_text = to_csv(oracle)
        self.assertIn("example_id", csv_text.splitlines()[0])
        self.assertEqual(len(csv_text.splitlines()), oracle.n + 1)

    def test_write_report_by_extension(self):
        oracle, _, _ = make_reports()
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("r.md", "r.html", "r.csv", "r.json"):
                path = write_report(oracle, Path(tmp) / name)
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 50)

    def test_compare_reports(self):
        oracle, rule, _ = make_reports()
        comparison = compare_reports(oracle, rule)
        self.assertEqual(comparison["winner"], "oracle")
        self.assertEqual(comparison["shared_examples"], oracle.n)
        self.assertIn("oracle vs", comparison_markdown(comparison))


class TestStorageAndLeaderboard(unittest.TestCase):
    def test_json_store(self):
        oracle, rule, _ = make_reports()
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonStore(Path(tmp) / "runs")
            store.save(oracle)
            store.save(rule)
            self.assertEqual(len(store.list_runs()), 2)
            loaded = store.load(oracle.run_id)
            self.assertEqual(loaded.model, "oracle")
            self.assertTrue(store.delete(oracle.run_id))
            self.assertFalse(store.delete(oracle.run_id))
            with self.assertRaises(NotFoundError):
                store.load("run-missing")

    def test_sqlite_store(self):
        oracle, rule, _ = make_reports()
        with tempfile.TemporaryDirectory() as tmp:
            with SqliteStore(Path(tmp) / "runs.db") as store:
                store.save(oracle)
                store.save(rule)
                self.assertEqual(len(store.list_runs()), 2)
                self.assertEqual(len(store.list_runs(model="oracle")), 1)
                self.assertEqual(store.best_run("builtin")["model"], "oracle")
                self.assertEqual(store.load(rule.run_id).model, "rule-based-arabic")
                self.assertTrue(store.delete(rule.run_id))
                with self.assertRaises(NotFoundError):
                    store.load(rule.run_id)

    def test_leaderboard_ranking(self):
        reports = make_reports()
        entries = rank_reports(reports)
        self.assertEqual(entries[0].model, "oracle")
        self.assertEqual(entries[-1].model, "echo")
        md = leaderboard_markdown(entries)
        self.assertIn("| 1 | oracle |", md)

    def test_elo(self):
        self.assertAlmostEqual(expected_score(1500, 1500), 0.5)
        new_a, new_b = elo_update(1500, 1500, 1.0)
        self.assertGreater(new_a, 1500)
        self.assertLess(new_b, 1500)
        with self.assertRaises(ValueError):
            elo_update(1500, 1500, 0.7)
        oracle, rule, _ = make_reports()
        board = EloBoard()
        board.record_from_reports(oracle, rule)
        standings = board.standings()
        self.assertEqual(standings[0]["model"], "oracle")
        self.assertGreater(standings[0]["games"], 0)

    def test_win_rate_matrix(self):
        reports = make_reports()
        matrix = win_rate_matrix(reports)
        self.assertEqual(matrix["oracle"]["oracle"], 0.5)
        self.assertGreater(matrix["oracle"]["echo"], 0.5)
        self.assertLess(matrix["echo"]["oracle"], 0.5)


if __name__ == "__main__":
    unittest.main()
