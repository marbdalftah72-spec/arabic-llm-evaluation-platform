"""Evaluation metrics, all Arabic-normalization aware.

Covers exact/contains matching, token F1, ROUGE-N/L, BLEU, chrF, edit
similarity, MCQ answer extraction, numeric matching and classification
precision/recall/F1 (per-label and macro).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

from .arabic_text import char_ngrams, extract_numbers, normalize_arabic, tokenize, word_ngrams
from .errors import MetricError
from .utils import clamp, safe_div


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if (prediction or "").strip() == (reference or "").strip() else 0.0


def normalized_exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_arabic(prediction) == normalize_arabic(reference) else 0.0


def contains_match(prediction: str, reference: str) -> float:
    ref = normalize_arabic(reference)
    if not ref:
        return 0.0
    return 1.0 if ref in normalize_arabic(prediction) else 0.0


def _overlap_f1(pred_items: Sequence, ref_items: Sequence) -> float:
    if not pred_items and not ref_items:
        return 1.0
    if not pred_items or not ref_items:
        return 0.0
    common = Counter(pred_items) & Counter(ref_items)
    hits = sum(common.values())
    precision = safe_div(hits, len(pred_items))
    recall = safe_div(hits, len(ref_items))
    return safe_div(2 * precision * recall, precision + recall)


def token_f1(prediction: str, reference: str) -> float:
    return _overlap_f1(tokenize(prediction), tokenize(reference))


def token_precision(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred:
        return 0.0
    return safe_div(sum((Counter(pred) & Counter(ref)).values()), len(pred))


def token_recall(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not ref:
        return 0.0
    return safe_div(sum((Counter(pred) & Counter(ref)).values()), len(ref))


def rouge_n(prediction: str, reference: str, n: int = 1) -> float:
    return _overlap_f1(word_ngrams(tokenize(prediction), n),
                       word_ngrams(tokenize(reference), n))


def _lcs_length(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token_a in a:
        cur = [0]
        for j, token_b in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if token_a == token_b else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(prediction: str, reference: str) -> float:
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    lcs = _lcs_length(pred, ref)
    precision = safe_div(lcs, len(pred))
    recall = safe_div(lcs, len(ref))
    return safe_div(2 * precision * recall, precision + recall)


def bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """Sentence BLEU with brevity penalty and add-one smoothing."""
    pred, ref = tokenize(prediction), tokenize(reference)
    if not pred or not ref:
        return 0.0
    log_sum = 0.0
    for n in range(1, max_n + 1):
        pred_grams = word_ngrams(pred, n)
        ref_grams = word_ngrams(ref, n)
        hits = sum((Counter(pred_grams) & Counter(ref_grams)).values())
        precision = (hits + 1) / (len(pred_grams) + 1)
        log_sum += math.log(precision) / max_n
    brevity = 1.0 if len(pred) >= len(ref) else math.exp(1 - len(ref) / len(pred))
    return clamp(brevity * math.exp(log_sum))


def chrf(prediction: str, reference: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF: character n-gram F-score, robust for morphologically rich Arabic."""
    scores = []
    for n in range(1, max_n + 1):
        pred_grams = char_ngrams(prediction, n)
        ref_grams = char_ngrams(reference, n)
        if not pred_grams or not ref_grams:
            continue
        hits = sum((Counter(pred_grams) & Counter(ref_grams)).values())
        precision = safe_div(hits, len(pred_grams))
        recall = safe_div(hits, len(ref_grams))
        denom = beta * beta * precision + recall
        scores.append(safe_div((1 + beta * beta) * precision * recall, denom))
    return clamp(sum(scores) / len(scores)) if scores else 0.0


def levenshtein(a: str, b: str) -> int:
    a, b = normalize_arabic(a), normalize_arabic(b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(prediction: str, reference: str) -> float:
    a, b = normalize_arabic(prediction), normalize_arabic(reference)
    if not a and not b:
        return 1.0
    return clamp(1.0 - safe_div(levenshtein(a, b), max(len(a), len(b))))


_CHOICE_LETTERS = {"ا": 0, "أ": 0, "ب": 1, "ج": 2, "د": 3, "ه": 4,
                   "a": 0, "b": 1, "c": 2, "d": 3, "e": 4}


def extract_choice(prediction: str, choices: Sequence[str]) -> Optional[int]:
    """Extract an MCQ answer: explicit letter, else best choice-text overlap."""
    if not choices:
        return None
    normalized = normalize_arabic(prediction)
    # The letter must stand alone (not be part of a word like «لا» or «اعرف»).
    match = re.search(
        r"(?:الاجابه|الخيار|answer|option)?\s*[:\-]?\s*(?<![\w])\(?([abcdهجدبا])\)?(?![\w])",
        normalized)
    # Only trust a bare letter when the output is short or explicitly marked.
    if match and (len(normalized.split()) <= 4 or "اجابه" in normalized or "خيار" in normalized):
        idx = _CHOICE_LETTERS.get(match.group(1))
        if idx is not None and idx < len(choices):
            return idx
    best_idx, best_score = None, 0.0
    for i, choice in enumerate(choices):
        score = token_f1(prediction, choice)
        if normalize_arabic(choice) and normalize_arabic(choice) in normalized:
            score = max(score, 0.9)
        if score > best_score:
            best_idx, best_score = i, score
    return best_idx if best_score > 0 else None


def mcq_accuracy(prediction: str, reference: str, choices: Sequence[str]) -> float:
    if not choices:
        return normalized_exact_match(prediction, reference)
    gold = None
    for i, choice in enumerate(choices):
        if normalize_arabic(choice) == normalize_arabic(reference):
            gold = i
            break
    if gold is None:
        letter = normalize_arabic(reference)[:1]
        gold = _CHOICE_LETTERS.get(letter)
    if gold is None:
        return normalized_exact_match(prediction, reference)
    return 1.0 if extract_choice(prediction, choices) == gold else 0.0


def numeric_match(prediction: str, reference: str, tolerance: float = 1e-6) -> float:
    pred_nums, ref_nums = extract_numbers(prediction), extract_numbers(reference)
    if not ref_nums:
        return normalized_exact_match(prediction, reference)
    if not pred_nums:
        return 0.0
    return 1.0 if any(abs(p - ref_nums[0]) <= tolerance for p in pred_nums) else 0.0


def length_ratio(prediction: str, reference: str) -> float:
    pred_len, ref_len = len(tokenize(prediction)), len(tokenize(reference))
    if ref_len == 0:
        return 0.0
    return clamp(safe_div(min(pred_len, ref_len), max(pred_len, ref_len)))


# --- classification -------------------------------------------------------

def classification_report(predicted: Sequence[str], gold: Sequence[str]) -> Dict[str, Dict[str, float]]:
    if len(predicted) != len(gold):
        raise MetricError("predicted and gold must have equal length")
    labels = sorted(set(gold) | set(predicted))
    report: Dict[str, Dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for p, g in zip(predicted, gold) if p == label and g == label)
        fp = sum(1 for p, g in zip(predicted, gold) if p == label and g != label)
        fn = sum(1 for p, g in zip(predicted, gold) if p != label and g == label)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        report[label] = {
            "precision": precision,
            "recall": recall,
            "f1": safe_div(2 * precision * recall, precision + recall),
            "support": float(tp + fn),
        }
    if labels:
        report["macro"] = {
            key: sum(report[l][key] for l in labels) / len(labels)
            for key in ("precision", "recall", "f1")
        }
        report["macro"]["support"] = float(len(gold))
        report["accuracy"] = {"precision": 0.0, "recall": 0.0,
                               "f1": safe_div(sum(1 for p, g in zip(predicted, gold) if p == g), len(gold)),
                               "support": float(len(gold))}
    return report


def confusion_matrix(predicted: Sequence[str], gold: Sequence[str]) -> Dict[str, Dict[str, int]]:
    labels = sorted(set(gold) | set(predicted))
    matrix = {g: {p: 0 for p in labels} for g in labels}
    for p, g in zip(predicted, gold):
        matrix[g][p] += 1
    return matrix


# --- registry -------------------------------------------------------------

MetricFn = Callable[[str, str], float]

METRICS: Dict[str, MetricFn] = {
    "exact_match": normalized_exact_match,
    "raw_exact_match": exact_match,
    "contains": contains_match,
    "token_f1": token_f1,
    "token_precision": token_precision,
    "token_recall": token_recall,
    "rouge_1": lambda p, r: rouge_n(p, r, 1),
    "rouge_2": lambda p, r: rouge_n(p, r, 2),
    "rouge_l": rouge_l,
    "bleu": bleu,
    "chrf": chrf,
    "edit_similarity": edit_similarity,
    "numeric_match": numeric_match,
    "length_ratio": length_ratio,
}

DEFAULT_METRICS = ["exact_match", "contains", "token_f1", "rouge_l", "chrf"]


def score_pair(prediction: str, reference: str,
               metric_names: Optional[Sequence[str]] = None) -> Dict[str, float]:
    names = list(metric_names or DEFAULT_METRICS)
    out: Dict[str, float] = {}
    for name in names:
        fn = METRICS.get(name)
        if fn is None:
            raise MetricError(f"unknown metric: {name}")
        out[name] = float(fn(prediction, reference))
    return out


def aggregate_scores(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = sorted({k for row in rows for k in row})
    # Average each metric over the rows that actually have it (e.g.
    # mcq_accuracy only exists on MCQ rows and must not be diluted).
    return {
        k: safe_div(sum(r[k] for r in rows if k in r),
                    sum(1 for r in rows if k in r))
        for k in keys
    }
