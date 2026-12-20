import unittest

from arabic_llm_eval.config import EvalConfig
from arabic_llm_eval.errors import NotFoundError, ProviderError
from arabic_llm_eval.models import Example, Prediction, TaskType
from arabic_llm_eval.providers import (
    CallableProvider, EchoProvider, HTTPProvider, MockProvider,
    OracleProvider, RuleBasedArabicProvider, get_provider,
)
from arabic_llm_eval.runners import Evaluator, evaluate
from arabic_llm_eval.suites import get_suite, list_suites


class TestProviders(unittest.TestCase):
    def test_echo_mock_oracle(self):
        example = Example("سؤال؟", "جواب")
        self.assertEqual(EchoProvider().generate(example), "سؤال؟")
        self.assertEqual(OracleProvider().generate(example), "جواب")
        mock = MockProvider({"سؤال": "جواب مخصص"})
        self.assertEqual(mock.generate(example), "جواب مخصص")
        self.assertEqual(MockProvider().generate(example), "لا أعرف")

    def test_callable_provider_type_check(self):
        provider = CallableProvider(lambda e: "نص")
        self.assertEqual(provider.generate(Example("س", "ج")), "نص")
        bad = CallableProvider(lambda e: 42)
        with self.assertRaises(ProviderError):
            bad.generate(Example("س", "ج"))

    def test_rule_based_sentiment_dialect_mcq(self):
        provider = RuleBasedArabicProvider()
        self.assertEqual(provider.generate(
            Example("فيلم رائع جميل", "إيجابي", TaskType.SENTIMENT)), "إيجابي")
        self.assertEqual(provider.generate(
            Example("خدمة سيئة فظيعة", "سلبي", TaskType.SENTIMENT)), "سلبي")
        self.assertEqual(provider.generate(
            Example("أنا عايز أروح دلوقتي", "مصرية", TaskType.DIALECT)), "مصرية")
        mcq = Example("ما عاصمة مصر؟", "القاهرة", TaskType.MCQ,
                      choices=["القاهرة", "الرياض"])
        self.assertIn(provider.generate(mcq), mcq.choices)
        self.assertEqual(provider.generate(
            Example("ما عاصمة مصر؟", "القاهرة", TaskType.QA)), "القاهرة")

    def test_provider_registry_and_http_validation(self):
        self.assertEqual(get_provider("oracle").name, "oracle")
        with self.assertRaises(ProviderError):
            get_provider("nope")
        with self.assertRaises(ProviderError):
            HTTPProvider("ftp://x", "model")
        http = HTTPProvider("https://example.com/v1", "model-x")
        payload = http._payload(Example("سؤال", "جواب"))
        self.assertEqual(payload["model"], "model-x")
        self.assertEqual(payload["messages"][0]["role"], "system")


class TestSuitesAndRunner(unittest.TestCase):
    def test_suites_exist(self):
        names = list_suites()
        for expected in ("builtin", "mcq", "qa", "sentiment", "dialect",
                         "generation", "safety"):
            self.assertIn(expected, names)
        self.assertGreaterEqual(len(get_suite("builtin")), 25)
        with self.assertRaises(NotFoundError):
            get_suite("nope")

    def test_oracle_scores_perfectly(self):
        report = evaluate(OracleProvider(), get_suite("qa"), suite="qa")
        self.assertEqual(report.aggregate["exact_match"], 1.0)
        self.assertEqual(report.mean_primary, 1.0)
        self.assertEqual(report.error_rate, 0.0)
        self.assertEqual(report.failures(), [])

    def test_rule_based_beats_echo_on_builtin(self):
        examples = get_suite("builtin")
        rule = evaluate(RuleBasedArabicProvider(), examples, suite="builtin")
        echo = evaluate(EchoProvider(), examples, suite="builtin")
        self.assertGreater(rule.mean_primary, echo.mean_primary)
        self.assertIn("mcq", rule.by_task())
        self.assertIn("primary_ci95", rule.metadata)

    def test_provider_errors_become_data(self):
        def boom(example):
            raise RuntimeError("model down")
        report = Evaluator(EvalConfig(max_retries=1)).run(
            CallableProvider(boom, name="broken"),
            [Example("س", "ج")], suite="t")
        self.assertEqual(report.error_rate, 1.0)
        self.assertIn("model down", report.results[0].prediction.error)

    def test_retry_recovers(self):
        calls = {"n": 0}
        def flaky(example):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient")
            return "جواب"
        report = Evaluator(EvalConfig(max_retries=2)).run(
            CallableProvider(flaky), [Example("س", "جواب")], suite="t")
        self.assertEqual(report.error_rate, 0.0)
        self.assertEqual(report.mean_primary, 1.0)

    def test_evaluate_predictions_and_judge(self):
        examples = [Example("ما عاصمة مصر؟", "القاهرة"),
                    Example("ما عاصمة السعودية؟", "الرياض")]
        predictions = [Prediction(examples[0].id, "القاهرة", model="m")]
        report = Evaluator(EvalConfig(use_judge=True)).evaluate_predictions(
            examples, predictions, model="m", suite="t")
        self.assertEqual(report.n, 2)
        self.assertIn("judge_score", report.results[0].scores)
        self.assertEqual(report.results[1].prediction.error, "missing prediction")

    def test_report_roundtrip_dict(self):
        report = evaluate(OracleProvider(), get_suite("sentiment"), suite="sentiment")
        restored = type(report).from_dict(report.to_dict())
        self.assertEqual(restored.run_id, report.run_id)
        self.assertEqual(restored.n, report.n)
        self.assertAlmostEqual(restored.mean_primary, report.mean_primary)


if __name__ == "__main__":
    unittest.main()
