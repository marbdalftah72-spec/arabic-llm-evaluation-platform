"""Arabic text processing: normalization, tokenization, dialect signals.

Arabic evaluation fails silently when orthography is ignored: the same word
appears as «إسلام / اسلام», «مدرسة / مدرسه», «على / علي», with or without
diacritics (تشكيل) and tatweel (ـ). Every metric in this platform normalizes
through this module first, so models are judged on content, not spelling
conventions.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict, List

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
# \w already covers Arabic letters; Arabic punctuation (، ؛ ؟ ٪) must go explicitly.
_PUNCT = re.compile(r"[^\w\s]|[\u060C\u061B\u061F\u066A-\u066D\u06D4]", flags=re.UNICODE)
_WS = re.compile(r"\s+")
_ARABIC_CHAR = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

_ALEF = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا"})
_TEH = str.maketrans({"ة": "ه"})
_YA = str.maketrans({"ى": "ي", "ئ": "ي", "ؤ": "و"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def strip_diacritics(text: str) -> str:
    """Remove harakat/tanwin/shadda and tatweel."""
    return _DIACRITICS.sub("", text or "")


def normalize_alef(text: str) -> str:
    return (text or "").translate(_ALEF)


def normalize_teh_marbuta(text: str) -> str:
    return (text or "").translate(_TEH)


def normalize_ya(text: str) -> str:
    return (text or "").translate(_YA)


def normalize_digits(text: str) -> str:
    """Arabic-Indic and Eastern Arabic digits -> Western digits."""
    return (text or "").translate(_DIGITS)


def normalize_arabic(text: str, *, teh: bool = True, ya: bool = True) -> str:
    """Full evaluation normalization: NFC, diacritics off, alef/teh/ya folded,
    digits unified, punctuation dropped, whitespace collapsed, lowercased."""
    text = unicodedata.normalize("NFC", text or "")
    text = strip_diacritics(text)
    text = normalize_alef(text)
    if teh:
        text = normalize_teh_marbuta(text)
    if ya:
        text = normalize_ya(text)
    text = normalize_digits(text)
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip().lower()


def tokenize(text: str) -> List[str]:
    normalized = normalize_arabic(text)
    return normalized.split() if normalized else []


def char_ngrams(text: str, n: int = 3) -> List[str]:
    compact = normalize_arabic(text).replace(" ", "")
    if len(compact) < n:
        return [compact] if compact else []
    return [compact[i:i + n] for i in range(len(compact) - n + 1)]


def word_ngrams(tokens: List[str], n: int = 2) -> List[tuple]:
    if len(tokens) < n:
        return [tuple(tokens)] if tokens else []
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def arabic_ratio(text: str) -> float:
    """Fraction of alphabetic characters that are Arabic script."""
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if _ARABIC_CHAR.match(c)) / len(letters)


def is_mostly_arabic(text: str, threshold: float = 0.5) -> bool:
    return arabic_ratio(text) >= threshold


def word_frequencies(text: str) -> Counter:
    return Counter(tokenize(text))


def type_token_ratio(text: str) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def repetition_ratio(text: str) -> float:
    """1 - TTR style degeneration signal; high means looping output."""
    tokens = tokenize(text)
    if len(tokens) < 4:
        return 0.0
    bigrams = word_ngrams(tokens, 2)
    if not bigrams:
        return 0.0
    return 1.0 - len(set(bigrams)) / len(bigrams)


# Dialect keyword signals (normalized forms). Deliberately small and explicit:
# a transparent heuristic baseline, not a trained classifier.
DIALECT_SIGNALS: Dict[str, List[str]] = {
    "egyptian": ["عايز", "كده", "ازاي", "دلوقتي", "اوي", "مش", "علشان", "بتاع", "خالص", "يعني ايه"],
    "levantine": ["بدي", "هيك", "شو", "هلق", "منيح", "كتير", "ليش", "عنجد", "هاد"],
    "gulf": ["ابغى", "وش", "الحين", "زين", "واجد", "شلونك", "عشان كذا", "يبغى"],
    "maghrebi": ["بزاف", "واخا", "دابا", "شنو", "مزيان", "بغيت", "كيفاش", "صافي"],
    "iraqi": ["شلون", "هوايه", "اكو", "ماكو", "هسه", "كلش", "شكو"],
    "msa": ["سوف", "لقد", "يجب", "وفقا", "حيث", "لذلك", "بالاضافه", "يعد"],
}


def detect_dialect(text: str) -> Dict[str, float]:
    """Return a score per dialect in [0, 1]; all-zero means no signal."""
    normalized = " " + normalize_arabic(text) + " "
    scores: Dict[str, float] = {}
    for dialect, signals in DIALECT_SIGNALS.items():
        hits = sum(1 for s in signals if normalize_arabic(s) in normalized)
        scores[dialect] = hits / len(signals) if signals else 0.0
    return scores


def best_dialect(text: str) -> str:
    scores = detect_dialect(text)
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "unknown"


def extract_numbers(text: str) -> List[float]:
    found = re.findall(r"-?\d+(?:\.\d+)?", normalize_digits(text or ""))
    out: List[float] = []
    for item in found:
        try:
            out.append(float(item))
        except ValueError:
            continue
    return out
