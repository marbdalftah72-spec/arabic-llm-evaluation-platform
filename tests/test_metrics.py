import unittest

from arabic_llm_eval.errors import MetricError
from arabic_llm_eval.metrics import (
    aggregate_scores, bleu, chrf, classification_report, confusion_matrix,
    contains_match, edit_similarity, exact_match, extract_choice,
    levenshtein, mcq_accuracy, normalized_exact_match, numeric_match,
    rouge_l, rouge_n, score_pair, token_f1,
)

CHOICES = ["القاهرة", "الإسكندرية", "الجيزة", "الأقصر"]


class TestMetrics(unittest.TestCase):
    def test_exact_vs_normalized(self):
        self.assertEqual(exact_match("القاهرة", "القاهرة"), 1.0)
        self.assertEqual(exact_match("القاهره", "القاهرة"), 0.0)
        self.assertEqual(normalized_exact_match("القاهره", "القاهرة"), 1.0)
        self.assertEqual(normalized_exact_match("إسلام", "اسلام"), 1.0)

    def test_contains(self):
        self.assertEqual(contains_match("العاصمة هي القاهرة.", "القاهرة"), 1.0)
        self.assertEqual(contains_match("العاصمة هي الرياض", "القاهرة"), 0.0)
        self.assertEqual(contains_match("أي شيء", ""), 0.0)

    def test_token_f1(self):
        self.assertEqual(token_f1("العلم نور", "العلم نور"), 1.0)
        self.assertEqual(token_f1("العلم", "النور"), 0.0)
        self.assertAlmostEqual(token_f1("العلم نور الحياة", "العلم نور"), 0.8)

    def test_rouge(self):
        self.assertEqual(rouge_n("العلم نور", "العلم نور", 1), 1.0)
        self.assertGreater(rouge_l("العلم نور الحياة", "العلم نور"), 0.5)
        self.assertEqual(rouge_l("", ""), 1.0)
        self.assertEqual(rouge_l("العلم", ""), 0.0)

    def test_bleu_and_chrf(self):
        text = "الذكاء الاصطناعي يغير العالم بسرعة كبيرة"
        self.assertGreater(bleu(text, text), 0.9)
        self.assertEqual(bleu("", text), 0.0)
        self.assertGreater(chrf(text, text), 0.95)
        self.assertLess(chrf("مرحبا", "وداعا تماما مختلف"), 0.5)

    def test_edit_distance(self):
        self.assertEqual(levenshtein("كتاب", "كتاب"), 0)
        self.assertEqual(edit_similarity("كتاب", "كتاب"), 1.0)
        self.assertLess(edit_similarity("كتاب", "قلم رصاص طويل"), 0.5)

    def test_extract_choice_letter(self):
        self.assertEqual(extract_choice("أ", CHOICES), 0)
        self.assertEqual(extract_choice("الإجابة: ب", CHOICES), 1)
        self.assertEqual(extract_choice("b", CHOICES), 1)

    def test_extract_choice_text(self):
        self.assertEqual(extract_choice("العاصمة هي الإسكندرية", CHOICES), 1)
        self.assertIsNone(extract_choice("لا أعرف شيئا", CHOICES))
        self.assertIsNone(extract_choice("أ", []))

    def test_mcq_accuracy(self):
        self.assertEqual(mcq_accuracy("أ) القاهرة", "القاهرة", CHOICES), 1.0)
        self.assertEqual(mcq_accuracy("الجيزة", "القاهرة", CHOICES), 0.0)
        self.assertEqual(mcq_accuracy("القاهرة", "أ", CHOICES), 1.0)

    def test_numeric_match_arabic_digits(self):
        self.assertEqual(numeric_match("الناتج ٤٢", "42"), 1.0)
        self.assertEqual(numeric_match("الناتج ٤١", "42"), 0.0)
        self.assertEqual(numeric_match("لا رقم", "42"), 0.0)

    def test_classification_report(self):
        gold = ["إيجابي", "سلبي", "إيجابي", "محايد"]
        pred = ["إيجابي", "إيجابي", "إيجابي", "محايد"]
        report = classification_report(pred, gold)
        self.assertAlmostEqual(report["accuracy"]["f1"], 0.75)
        self.assertAlmostEqual(report["إيجابي"]["recall"], 1.0)
        self.assertIn("macro", report)
        with self.assertRaises(MetricError):
            classification_report(["a"], ["a", "b"])

    def test_confusion_matrix(self):
        matrix = confusion_matrix(["a", "b", "a"], ["a", "a", "a"])
        self.assertEqual(matrix["a"]["a"], 2)
        self.assertEqual(matrix["a"]["b"], 1)

    def test_score_pair_and_aggregate(self):
        scores = score_pair("القاهرة", "القاهرة")
        self.assertEqual(scores["exact_match"], 1.0)
        with self.assertRaises(MetricError):
            score_pair("a", "b", ["no_such_metric"])
        agg = aggregate_scores([{"x": 1.0}, {"x": 0.0, "y": 0.5}])
        # each metric averages over rows that have it (mcq_accuracy semantics)
        self.assertEqual(agg, {"x": 0.5, "y": 0.5})
        self.assertEqual(aggregate_scores([]), {})


if __name__ == "__main__":
    unittest.main()
