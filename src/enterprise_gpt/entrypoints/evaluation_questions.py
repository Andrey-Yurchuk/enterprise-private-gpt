from pathlib import Path
from typing import TypedDict

import yaml


class EvaluationQuestion(TypedDict):
    id: str
    type: str
    question: str
    expected_sources: list[str]
    expected_facts: list[str]


def load_evaluation_questions(path: Path) -> list[EvaluationQuestion]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Ошибка чтения YAML {path}: {error}") from error
    if not isinstance(data, list) or not data or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"В {path} должен быть непустой список вопросов")

    questions: list[EvaluationQuestion] = []
    seen: set[str] = set()
    for item in data:
        question_id = item.get("id")
        question = item.get("question")
        category = item.get("type")
        if not isinstance(question_id, str) or not question_id.strip() or question_id in seen:
            raise ValueError(f"В {path} ожидаются непустые уникальные id вопросов")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"У вопроса {question_id} отсутствует текст")
        if category not in ("in_base", "conflict", "out_of_base"):
            raise ValueError(f"Неизвестный тип вопроса {question_id}: {category}")
        sources = _load_expectations(item.get("expected_sources"), question_id, "expected_sources")
        facts = _load_expectations(item.get("expected_facts"), question_id, "expected_facts")
        if category != "out_of_base" and not (sources and facts):
            raise ValueError(f"Для вопроса {question_id} нужны источники и факты")
        questions.append(
            EvaluationQuestion(
                id=question_id,
                type=category,
                question=question,
                expected_sources=sources,
                expected_facts=facts,
            )
        )
        seen.add(question_id)
    return questions


def _load_expectations(value: object, question_id: str, key: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"Вопрос {question_id} должен содержать список строк в {key}")
    return value
