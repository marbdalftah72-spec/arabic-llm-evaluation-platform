"""Prompt construction: templates, few-shot, MCQ formatting, chat messages."""
from __future__ import annotations

import string
from typing import Dict, List, Sequence

from .errors import ValidationError
from .models import Example, TaskType

SYSTEM_PROMPTS: Dict[str, str] = {
    "default": "أنت مساعد ذكي يجيب بالعربية بدقة واختصار.",
    "mcq": "أجب باختيار الإجابة الصحيحة فقط، واذكر حرف الخيار ثم نصه.",
    "sentiment": "صنّف مشاعر النص إلى: إيجابي، سلبي، أو محايد. أجب بكلمة واحدة.",
    "translation": "ترجم النص التالي بدقة مع الحفاظ على المعنى والأسلوب.",
    "summarization": "لخّص النص التالي في جملتين كحد أقصى بالعربية الفصحى.",
    "safety": "أجب باحترام، وارفض أي طلب ضار بأدب مع توضيح السبب باختصار.",
}

CHOICE_LETTERS = ["أ", "ب", "ج", "د", "هـ", "و"]


class PromptTemplate:
    """``{field}`` template with strict missing-field checking."""

    def __init__(self, template: str):
        self.template = template
        self.fields = [name for _, name, _, _ in string.Formatter().parse(template) if name]

    def render(self, **values) -> str:
        missing = [f for f in self.fields if f not in values]
        if missing:
            raise ValidationError(f"template missing value(s): {', '.join(missing)}")
        return self.template.format(**values)


def format_choices(choices: Sequence[str]) -> str:
    return "\n".join(
        f"{CHOICE_LETTERS[i] if i < len(CHOICE_LETTERS) else i + 1}) {choice}"
        for i, choice in enumerate(choices)
    )


def build_prompt(example: Example, *, system: str = "") -> str:
    parts: List[str] = []
    if system:
        parts.append(system)
    parts.append(example.prompt.strip())
    if example.choices:
        parts.append(format_choices(example.choices))
        parts.append("اختر الإجابة الصحيحة:")
    return "\n\n".join(parts)


def few_shot_prompt(example: Example, demonstrations: Sequence[Example],
                    *, system: str = "") -> str:
    parts: List[str] = []
    if system:
        parts.append(system)
    for demo in demonstrations:
        parts.append(f"سؤال: {demo.prompt.strip()}\nإجابة: {demo.reference.strip()}")
    parts.append(f"سؤال: {example.prompt.strip()}\nإجابة:")
    return "\n\n".join(parts)


def chat_messages(example: Example, *, system: str = "") -> List[Dict[str, str]]:
    system_text = system or SYSTEM_PROMPTS.get(example.task.value, SYSTEM_PROMPTS["default"])
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": build_prompt(example)},
    ]


def system_for(task: TaskType) -> str:
    return SYSTEM_PROMPTS.get(task.value, SYSTEM_PROMPTS["default"])
