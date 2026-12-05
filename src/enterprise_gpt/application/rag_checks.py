"""Проверки ответа по эталонным фразам и источникам контекста."""

import re
from collections.abc import Sequence
from unicodedata import normalize

from enterprise_gpt.application.prompts import REFUSAL_TEXT


def _normalize(text: str) -> str:
    text = " ".join(normalize("NFKC", text).casefold().replace("ё", "е").split())
    text = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", text)
    return re.sub(r"(?<!\d)0(?=\d:\d{2}(?!\d))", "", text)


def is_refusal(text: str) -> bool:
    return _normalize(text).rstrip(".") == _normalize(REFUSAL_TEXT).rstrip(".")


def missing_facts(text: str, facts: Sequence[str]) -> list[str]:
    normalized_text = _normalize(text)
    missing: list[str] = []
    for fact in facts:
        normalized_fact = _normalize(fact)
        pattern = re.escape(normalized_fact)
        if normalized_fact[0].isdigit():
            pattern = rf"(?<!\d){pattern}"
        if normalized_fact[-1].isdigit():
            pattern = rf"{pattern}(?!\d)"
        if not re.search(pattern, normalized_text):
            missing.append(fact)
    return missing
