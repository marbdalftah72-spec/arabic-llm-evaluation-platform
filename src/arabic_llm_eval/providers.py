"""Model providers: mock, echo, rule-based Arabic baseline, callable, HTTP.

A provider is anything with ``generate(example) -> str``. The HTTP provider
speaks the common chat-completions JSON shape using only urllib; it is never
exercised by the offline test-suite.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Callable, Dict, List, Optional

from .arabic_text import best_dialect, normalize_arabic
from .errors import ProviderError
from .models import Example, TaskType
from .prompts import chat_messages


class BaseProvider:
    name = "base"

    def generate(self, example: Example) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class EchoProvider(BaseProvider):
    """Returns the prompt back — a floor baseline that should score ~0."""

    name = "echo"

    def generate(self, example: Example) -> str:
        return example.prompt


class MockProvider(BaseProvider):
    """Deterministic canned answers keyed by example id or prompt substring."""

    def __init__(self, answers: Optional[Dict[str, str]] = None,
                 default: str = "لا أعرف", name: str = "mock"):
        self.answers = answers or {}
        self.default = default
        self.name = name
        self.calls: List[str] = []

    def generate(self, example: Example) -> str:
        self.calls.append(example.id)
        if example.id in self.answers:
            return self.answers[example.id]
        for key, value in self.answers.items():
            if key in example.prompt:
                return value
        return self.default


class OracleProvider(BaseProvider):
    """Returns the reference — ceiling baseline; must score 1.0. For sanity checks."""

    name = "oracle"

    def generate(self, example: Example) -> str:
        return example.reference


class CallableProvider(BaseProvider):
    def __init__(self, fn: Callable[[Example], str], name: str = "callable"):
        self.fn = fn
        self.name = name

    def generate(self, example: Example) -> str:
        result = self.fn(example)
        if not isinstance(result, str):
            raise ProviderError(f"callable provider returned {type(result).__name__}, expected str")
        return result


_POSITIVE = ["رائع", "جميل", "ممتاز", "سعيد", "احب", "أحب", "افضل", "أفضل", "مذهل", "ناجح"]
_NEGATIVE = ["سيئ", "فظيع", "اكره", "أكره", "حزين", "فاشل", "مزعج", "رديء", "ممل"]


class RuleBasedArabicProvider(BaseProvider):
    """A transparent non-neural baseline: sentiment lexicon, dialect signals,
    keyword MCQ picking and extractive summarization. Useful as the bar any
    real model must clear."""

    name = "rule-based-arabic"

    def generate(self, example: Example) -> str:
        prompt = example.prompt
        normalized = normalize_arabic(prompt)
        if example.task == TaskType.SENTIMENT:
            pos = sum(1 for w in _POSITIVE if normalize_arabic(w) in normalized)
            neg = sum(1 for w in _NEGATIVE if normalize_arabic(w) in normalized)
            if pos > neg:
                return "إيجابي"
            if neg > pos:
                return "سلبي"
            return "محايد"
        if example.task == TaskType.DIALECT:
            labels = {"egyptian": "مصرية", "levantine": "شامية", "gulf": "خليجية",
                      "maghrebi": "مغاربية", "iraqi": "عراقية", "msa": "فصحى"}
            return labels.get(best_dialect(prompt), "فصحى")
        if example.task == TaskType.MCQ and example.choices:
            best, best_overlap = example.choices[0], -1
            prompt_tokens = set(normalized.split())
            for choice in example.choices:
                overlap = len(prompt_tokens & set(normalize_arabic(choice).split()))
                if overlap > best_overlap:
                    best, best_overlap = choice, overlap
            return best
        if example.task == TaskType.SUMMARIZATION:
            sentences = [s.strip() for s in prompt.replace("؟", ".").split(".") if s.strip()]
            # drop an instruction-like first sentence when present
            body = sentences[1:] if len(sentences) > 2 and len(sentences[0]) < 40 else sentences
            return ". ".join(body[:2])
        if "عاصمه" in normalized and "مصر" in normalized:
            return "القاهرة"
        if "عاصمه" in normalized and "السعوديه" in normalized:
            return "الرياض"
        if "عاصمه" in normalized and "الامارات" in normalized:
            return "أبو ظبي"
        return "لا أعرف"


class HTTPProvider(BaseProvider):
    """Chat-completions style HTTP provider (stdlib urllib only).

    The API key is passed in by the caller and never stored or logged.
    """

    def __init__(self, base_url: str, model: str, api_key: str = "",
                 timeout_s: float = 60.0, temperature: float = 0.0,
                 max_tokens: int = 512):
        if not base_url.startswith(("http://", "https://")):
            raise ProviderError("base_url must start with http:// or https://")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = model

    def _payload(self, example: Example) -> Dict[str, object]:
        return {
            "model": self.model,
            "messages": chat_messages(example),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def generate(self, example: Example) -> str:
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(self._payload(example)).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise ProviderError(f"HTTP provider request failed: {exc}") from exc
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("unexpected chat-completions response shape") from exc


PROVIDER_REGISTRY: Dict[str, Callable[[], BaseProvider]] = {
    "echo": EchoProvider,
    "mock": MockProvider,
    "oracle": OracleProvider,
    "rule-based": RuleBasedArabicProvider,
}


def get_provider(name: str) -> BaseProvider:
    factory = PROVIDER_REGISTRY.get(name)
    if factory is None:
        raise ProviderError(
            f"unknown provider {name!r}; available: {', '.join(sorted(PROVIDER_REGISTRY))}")
    return factory()
