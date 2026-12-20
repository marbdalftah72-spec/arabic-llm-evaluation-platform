"""Leaderboard: ranking runs and Elo ratings from pairwise outcomes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .models import RunReport
from .utils import safe_div


@dataclass
class LeaderboardEntry:
    model: str
    suite: str
    mean_primary: float
    n: int
    run_id: str
    aggregate: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "model": self.model, "suite": self.suite,
            "mean_primary": self.mean_primary, "n": self.n,
            "run_id": self.run_id, "aggregate": dict(self.aggregate),
        }


def rank_reports(reports: Sequence[RunReport]) -> List[LeaderboardEntry]:
    entries = [
        LeaderboardEntry(model=r.model, suite=r.suite,
                         mean_primary=r.mean_primary, n=r.n,
                         run_id=r.run_id, aggregate=dict(r.aggregate))
        for r in reports
    ]
    return sorted(entries, key=lambda e: (-e.mean_primary, e.model))


def leaderboard_markdown(entries: Sequence[LeaderboardEntry]) -> str:
    lines = ["# Leaderboard", "", "| Rank | Model | Suite | Score | n |",
             "|---|---|---|---|---|"]
    for i, entry in enumerate(entries, 1):
        lines.append(f"| {i} | {entry.model} | {entry.suite} | "
                     f"{entry.mean_primary:.4f} | {entry.n} |")
    return "\n".join(lines) + "\n"


def expected_score(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def elo_update(rating_a: float, rating_b: float, score_a: float,
               k: float = 32.0) -> tuple:
    """score_a in {1 win, 0.5 draw, 0 loss}. Returns (new_a, new_b)."""
    if score_a not in (0.0, 0.5, 1.0):
        raise ValueError("score_a must be 0, 0.5 or 1")
    exp_a = expected_score(rating_a, rating_b)
    exp_b = expected_score(rating_b, rating_a)
    return (rating_a + k * (score_a - exp_a),
            rating_b + k * ((1 - score_a) - exp_b))


class EloBoard:
    def __init__(self, initial: float = 1500.0, k: float = 32.0):
        self.initial = initial
        self.k = k
        self.ratings: Dict[str, float] = {}
        self.games: Dict[str, int] = {}

    def rating(self, model: str) -> float:
        return self.ratings.get(model, self.initial)

    def record(self, model_a: str, model_b: str, score_a: float) -> None:
        new_a, new_b = elo_update(self.rating(model_a), self.rating(model_b),
                                  score_a, self.k)
        self.ratings[model_a], self.ratings[model_b] = new_a, new_b
        self.games[model_a] = self.games.get(model_a, 0) + 1
        self.games[model_b] = self.games.get(model_b, 0) + 1

    def record_from_reports(self, a: RunReport, b: RunReport) -> None:
        """Per-example pairwise outcomes between two runs on shared ids."""
        scores_b = {r.example.id: r.primary_score for r in b.results}
        for result in a.results:
            other = scores_b.get(result.example.id)
            if other is None:
                continue
            if result.primary_score > other:
                self.record(a.model, b.model, 1.0)
            elif result.primary_score < other:
                self.record(a.model, b.model, 0.0)
            else:
                self.record(a.model, b.model, 0.5)

    def standings(self) -> List[Dict[str, object]]:
        return [
            {"model": model, "rating": round(rating, 1),
             "games": self.games.get(model, 0)}
            for model, rating in sorted(self.ratings.items(),
                                        key=lambda kv: -kv[1])
        ]


def win_rate_matrix(reports: Sequence[RunReport]) -> Dict[str, Dict[str, float]]:
    matrix: Dict[str, Dict[str, float]] = {}
    for a in reports:
        matrix[a.model] = {}
        scores_a = {r.example.id: r.primary_score for r in a.results}
        for b in reports:
            if a.model == b.model:
                matrix[a.model][b.model] = 0.5
                continue
            scores_b = {r.example.id: r.primary_score for r in b.results}
            shared = set(scores_a) & set(scores_b)
            wins = sum(1 for i in shared if scores_a[i] > scores_b[i])
            ties = sum(1 for i in shared if scores_a[i] == scores_b[i])
            matrix[a.model][b.model] = safe_div(wins + 0.5 * ties, len(shared))
    return matrix
