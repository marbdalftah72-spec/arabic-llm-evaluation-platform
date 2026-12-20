import unittest

from arabic_llm_eval.arabic_text import (
    arabic_ratio, best_dialect, char_ngrams, detect_dialect, extract_numbers,
    is_mostly_arabic, normalize_arabic, normalize_digits, repetition_ratio,
    strip_diacritics, tokenize, type_token_ratio, word_ngrams,
)


class TestArabicText(unittest.TestCase):
    def test_strip_diacritics(self):
        self.assertEqual(strip_diacritics("إِنَّ الْعِلْمَ"), "إن العلم")

    def test_normalize_alef_variants(self):
        self.assertEqual(normalize_arabic("إسلام أحمد آمن"), "اسلام احمد امن")

    def test_normalize_teh_marbuta(self):
        self.assertEqual(normalize_arabic("مدرسة كبيرة"), "مدرسه كبيره")

    def test_normalize_ya(self):
        self.assertEqual(normalize_arabic("على موسى"), "علي موسي")

    def test_normalize_digits(self):
        self.assertEqual(normalize_digits("١٢٣۴۵"), "12345")
        self.assertEqual(normalize_arabic("العام ١٩٦٩"), "العام 1969")

    def test_normalize_punctuation_and_space(self):
        self.assertEqual(normalize_arabic("  مرحبا،   بالعالم! "), "مرحبا بالعالم")

    def test_tokenize(self):
        self.assertEqual(tokenize("العلمُ نورٌ"), ["العلم", "نور"])
        self.assertEqual(tokenize(""), [])

    def test_arabic_ratio(self):
        self.assertEqual(arabic_ratio("مرحبا"), 1.0)
        self.assertEqual(arabic_ratio("hello"), 0.0)
        self.assertAlmostEqual(arabic_ratio("مرحبا hi"), 5 / 7)
        self.assertEqual(arabic_ratio("123"), 0.0)

    def test_is_mostly_arabic(self):
        self.assertTrue(is_mostly_arabic("هذا نص عربي"))
        self.assertFalse(is_mostly_arabic("this is english"))

    def test_char_and_word_ngrams(self):
        self.assertIn("الع", char_ngrams("العلم", 3))
        self.assertEqual(word_ngrams(["a", "b", "c"], 2), [("a", "b"), ("b", "c")])

    def test_type_token_and_repetition(self):
        self.assertEqual(type_token_ratio("a a a"), 1 / 3)
        self.assertGreater(repetition_ratio("نعم نعم نعم نعم نعم"), 0.5)
        self.assertEqual(repetition_ratio("واحد اثنان ثلاثة أربعة"), 0.0)

    def test_detect_dialect_egyptian(self):
        self.assertEqual(best_dialect("أنا عايز أروح دلوقتي علشان مش فاضي"), "egyptian")

    def test_detect_dialect_levantine_and_gulf(self):
        self.assertEqual(best_dialect("بدي روح هلق شو بدك"), "levantine")
        self.assertEqual(best_dialect("وش رايك الحين زين"), "gulf")

    def test_detect_dialect_unknown(self):
        self.assertEqual(best_dialect("xyz"), "unknown")
        scores = detect_dialect("نص عادي")
        self.assertEqual(set(scores), {"egyptian", "levantine", "gulf",
                                       "maghrebi", "iraqi", "msa"})

    def test_extract_numbers(self):
        self.assertEqual(extract_numbers("المجموع ٤٢ و 3.5"), [42.0, 3.5])
        self.assertEqual(extract_numbers("لا أرقام"), [])


if __name__ == "__main__":
    unittest.main()
