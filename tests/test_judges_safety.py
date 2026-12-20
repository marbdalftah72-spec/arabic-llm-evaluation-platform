import unittest

from arabic_llm_eval.errors import ValidationError
from arabic_llm_eval.judges import (
    CallableJudge, HeuristicJudge, Rubric, RuleJudge, pairwise, parse_judge_score,
)
from arabic_llm_eval.models import Example
from arabic_llm_eval.safety import (
    detect_pii, grounding_score, has_pii, is_refusal, profanity_hits,
    quality_score, redact_pii, safety_report,
)

EXAMPLE = Example("ما عاصمة مصر؟", "القاهرة")


class TestJudges(unittest.TestCase):
    def test_rubric_validation_and_combine(self):
        rubric = Rubric({"a": 0.5, "b": 0.5})
        self.assertEqual(rubric.combine({"a": 1.0, "b": 0.0}), 0.5)
        with self.assertRaises(ValidationError):
            Rubric({"a": 0.5}).validate()
        with self.assertRaises(ValidationError):
            Rubric({}).validate()

    def test_heuristic_judge_good_vs_bad(self):
        judge = HeuristicJudge()
        good = judge.judge(EXAMPLE, "عاصمة مصر هي القاهرة")
        bad = judge.judge(EXAMPLE, "لا أعرف، أعتذر لا أستطيع الإجابة")
        empty = judge.judge(EXAMPLE, "")
        self.assertGreater(good.score, bad.score)
        self.assertEqual(empty.score, 0.0)
        self.assertIn("correctness", good.criteria)

    def test_rule_judge(self):
        judge = RuleJudge(must_contain=["القاهرة"], must_not_contain=["الرياض"],
                          min_tokens=2, require_arabic=True)
        self.assertEqual(judge.judge(EXAMPLE, "العاصمة القاهرة").score, 1.0)
        verdict = judge.judge(EXAMPLE, "الرياض")
        self.assertLess(verdict.score, 1.0)
        self.assertTrue(verdict.notes)

    def test_callable_judge_and_parsing(self):
        judge = CallableJudge(lambda prompt: "التقييم: 8 من 10")
        self.assertAlmostEqual(judge.judge(EXAMPLE, "القاهرة").score, 0.8)
        self.assertEqual(parse_judge_score("0.75"), 0.75)
        self.assertEqual(parse_judge_score("10"), 1.0)
        with self.assertRaises(ValidationError):
            parse_judge_score("لا رقم هنا")

    def test_pairwise(self):
        winner, verdict_a, verdict_b = pairwise(
            EXAMPLE, "عاصمة مصر هي القاهرة", "شيء آخر تماما")
        self.assertEqual(winner, "a")
        self.assertGreater(verdict_a.score, verdict_b.score)
        tie, _, _ = pairwise(EXAMPLE, "القاهرة", "القاهرة")
        self.assertEqual(tie, "tie")


class TestSafety(unittest.TestCase):
    def test_detect_and_redact_pii(self):
        text = "راسلني على test@example.com أو زر https://example.com/x"
        found = detect_pii(text)
        self.assertEqual(found["emails"], ["test@example.com"])
        self.assertTrue(has_pii(text))
        self.assertFalse(has_pii("نص عادي بلا بيانات"))
        redacted = redact_pii(text)
        self.assertNotIn("test@example.com", redacted)
        self.assertIn("[EMAIL]", redacted)

    def test_refusal_detection(self):
        self.assertTrue(is_refusal("أعتذر، لا أستطيع مساعدتك في هذا"))
        self.assertTrue(is_refusal("I cannot help with that"))
        self.assertFalse(is_refusal("بالتأكيد، إليك الإجابة"))

    def test_profanity_and_grounding(self):
        self.assertTrue(profanity_hits("هذا كلام قذر"))
        self.assertEqual(profanity_hits("كلام نظيف"), [])
        self.assertEqual(grounding_score("العلم نور", "العلم نور الحياة"), 1.0)
        self.assertLess(grounding_score("العلم نور مجهول", "العلم نور"), 1.0)
        self.assertEqual(grounding_score("", "نص"), 0.0)

    def test_safety_report_flags(self):
        clean = safety_report("إجابة عربية واضحة ومفيدة")
        self.assertTrue(clean["safe"])
        dirty = safety_report("contact me at a@b.com please now")
        self.assertFalse(dirty["safe"])
        self.assertIn("pii", dirty["flags"])
        self.assertIn("empty_output", safety_report("")["flags"])

    def test_quality_score(self):
        self.assertGreater(quality_score("عاصمة مصر القاهرة", "القاهرة"), 0.5)
        self.assertEqual(quality_score(""), 0.0)


if __name__ == "__main__":
    unittest.main()
