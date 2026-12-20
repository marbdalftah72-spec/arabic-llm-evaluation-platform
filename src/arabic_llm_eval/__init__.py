"""Arabic LLM Evaluation Platform.

Stdlib-only benchmarking for Arabic language models: normalization-aware
metrics, builtin suites, heuristic judges, safety signals, persistence,
reporting, leaderboard/Elo, a CLI and a JSON API.
"""

__version__ = "1.0.0"

from .api import EvaluationAPI, create_wsgi_app
from .arabic_text import best_dialect, normalize_arabic, tokenize
from .config import EvalConfig
from .datasets import load_dataset, save_jsonl
from .errors import EvalError, ValidationError
from .judges import HeuristicJudge, Rubric, RuleJudge, pairwise
from .leaderboard import EloBoard, rank_reports
from .metrics import METRICS, score_pair
from .models import Example, Prediction, RunReport, TaskType
from .providers import (
    CallableProvider,
    EchoProvider,
    HTTPProvider,
    MockProvider,
    OracleProvider,
    RuleBasedArabicProvider,
    get_provider,
)
from .reporting import compare_reports, to_html, to_markdown
from .runners import Evaluator, evaluate
from .storage import JsonStore, SqliteStore
from .suites import get_suite, list_suites

__all__ = [
    "__version__",
    "CallableProvider", "EchoProvider", "EloBoard", "EvalConfig", "EvalError",
    "EvaluationAPI", "Evaluator", "Example", "HTTPProvider", "HeuristicJudge",
    "JsonStore", "METRICS", "MockProvider", "OracleProvider", "Prediction",
    "Rubric", "RuleBasedArabicProvider", "RuleJudge", "RunReport",
    "SqliteStore", "TaskType", "ValidationError",
    "best_dialect", "compare_reports", "create_wsgi_app", "evaluate",
    "get_provider", "get_suite", "list_suites", "load_dataset",
    "normalize_arabic", "pairwise", "rank_reports", "save_jsonl",
    "score_pair", "to_html", "to_markdown", "tokenize",
]
