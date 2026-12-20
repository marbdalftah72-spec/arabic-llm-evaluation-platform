"""Small shared helpers with no domain knowledge."""
from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from typing import Iterable, Iterator, List, Sequence, TypeVar

T = TypeVar("T")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_hash(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def slugify(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\u0600-\u06FF]+", "-", text, flags=re.UNICODE)
    return re.sub(r"-+", "-", text).strip("-") or "item"


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator else default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def chunked(items: Sequence[T], size: int) -> Iterator[List[T]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    for i in range(0, len(items), size):
        yield list(items[i:i + size])


def flatten(nested: Iterable[Iterable[T]]) -> List[T]:
    return [x for group in nested for x in group]


class Timer:
    """Context manager measuring wall-clock milliseconds."""

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.elapsed_ms = 0.0
        return self

    def __exit__(self, *exc) -> bool:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0
        return False
