# CLI reference

Install with `pip install .` for the `arabic-llm-eval` command, or run
`PYTHONPATH=src python3 -m arabic_llm_eval ...` from a checkout.

| Command | Purpose |
|---|---|
| `demo` | builtin suite vs rule-based baseline, summary + Markdown report |
| `suites` | list builtin suites with example counts |
| `metrics` | list registered metric names |
| `eval` | evaluate a provider (see flags below) |
| `score --prediction X --reference Y [--metrics a,b]` | score one pair as JSON |
| `normalize "نص"` | normalized text, Arabic ratio, dialect as JSON |
| `validate path` | dataset statistics + validation; exit 2 on problems |
| `leaderboard --providers a,b,c [--suite S]` | rank providers, Markdown table |
| `serve [--host H] [--port P]` | JSON API over WSGI |
| `--version` | print version |

## `eval` flags

```
--provider {echo,mock,oracle,rule-based}   (default: rule-based)
--suite {builtin,mcq,qa,sentiment,dialect,generation,safety}
--dataset PATH        JSONL/JSON/CSV file; overrides --suite
--out PATH            write report; format from extension (.md/.html/.csv/.json)
--judge               enable the heuristic rubric judge
--format {text,json}  stdout summary format
```

Exit codes: `0` success, `1` platform error (message on stderr),
`2` validation problems found (`validate`) or CLI usage error.
