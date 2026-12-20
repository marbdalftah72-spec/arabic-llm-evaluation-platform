# Metrics

## Normalization (applied before every metric)

`normalize_arabic` performs, in order: NFC unicode normalization → strip
diacritics/tatweel → fold alef variants (إ أ آ ٱ → ا) → teh marbuta (ة → ه) →
alef maksura and hamza carriers (ى ئ → ي, ؤ → و) → Arabic-Indic digits to
Western digits → drop punctuation (including ، ؛ ؟) → collapse whitespace →
lowercase. `القاهره`, `القاهرة` and `الْقَاهِرَةُ` therefore all match.

## Registry

| Metric | What it measures | Notes |
|---|---|---|
| `exact_match` | normalized string equality | primary for QA/MCQ-style answers |
| `raw_exact_match` | byte-level equality after strip | use to audit formatting strictness |
| `contains` | reference appears inside output | forgiving for verbose models |
| `token_f1` / `token_precision` / `token_recall` | bag-of-words overlap | multiset-aware |
| `rouge_1`, `rouge_2`, `rouge_l` | n-gram / LCS overlap F1 | summarization & generation |
| `bleu` | sentence BLEU, add-one smoothing, brevity penalty | translation; noisy on short outputs |
| `chrf` | character n-gram F-score (β=2) | robust for Arabic morphology |
| `edit_similarity` | 1 − normalized Levenshtein | near-miss spelling credit |
| `numeric_match` | first reference number appears in output | Arabic digits understood |
| `length_ratio` | min/max token-length ratio | verbosity signal |
| `mcq_accuracy` | extracted choice == gold choice | automatic for MCQ; accepts أ/ب/ج/د, a–d, or choice text |
| `judge_score` | rubric judge (below) | when `use_judge=True` |

## Primary score

Each scored example has a `primary_score`: the first available of
`exact_match`, `mcq_accuracy`, `token_f1`, `rouge_l`, `judge_score`, else the
mean of its scores. Run means, failure lists, paired comparisons, Elo and the
leaderboard all key off it. Note that with the default metric set,
`exact_match` is primary — for generation-heavy suites, configure
`EvalConfig(metrics=["token_f1", "rouge_l", "chrf"])` so a softer metric leads.

## Classification

`classification_report(predicted, gold)` returns per-label
precision/recall/F1/support plus `macro` averages and `accuracy`;
`confusion_matrix` returns the full gold×predicted grid. Labels are compared
as given — normalize them first if your label set has orthographic variants
(e.g. إيجابي vs ايجابي).

## Judge

`HeuristicJudge` combines relevance, correctness (vs reference), fluency
(Arabic ratio + non-repetition) and safety (PII/profanity) under a weighted
`Rubric` (weights must sum to 1). It is a transparent baseline, not a
substitute for human or strong-model judging — plug a real judge model in via
`CallableJudge`, which prompts it in Arabic and parses a 0–1 or 0–10 score.

## Caveats

- Overlap metrics reward copying the reference wording; pair them with the
  judge or human review for open generation.
- BLEU on single short sentences is unstable; prefer chrF/token F1 there.
- Dialect detection is a keyword-signal heuristic, useful for sanity checks,
  not a trained classifier.
