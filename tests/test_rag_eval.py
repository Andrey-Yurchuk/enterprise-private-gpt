import pytest

from enterprise_gpt.application.prompts import REFUSAL_TEXT
from enterprise_gpt.application.rag_checks import is_refusal, missing_facts
from enterprise_gpt.domain.answer import Answer
from enterprise_gpt.domain.answer_timings import AnswerTimings
from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk
from enterprise_gpt.entrypoints.evaluation_questions import EvaluationQuestion
from enterprise_gpt.entrypoints.rag_eval import EvaluationResult


@pytest.mark.parametrize("text", [REFUSAL_TEXT, " в базе знаний нет ответа на этот вопрос "])
def test_refusal_accepts_spacing_and_punctuation(text: str) -> None:
    assert is_refusal(text)
    assert not is_refusal(f"{text} Вот рецепт яблочного пирога.")


def test_fact_checks_normalize_numbers_without_matching_a_longer_number() -> None:
    answer = "Работа начинается с 8:00 до 10:30. Компенсация — 1\u202f200 ₽."

    assert missing_facts(answer, ["08:00", "10:30", "1200"]) == []
    assert missing_facts("131 календарный день, 1800 часов", ["31", "180"]) == ["31", "180"]


def test_result_distinguishes_wrong_source_from_a_missed_fact() -> None:
    question = EvaluationQuestion(
        id="vacation",
        type="conflict",
        question="Сколько дней отпуска?",
        expected_sources=["labor_rules.pdf"],
        expected_facts=["31"],
    )
    correct = RetrievedChunk(Chunk("a", "Отпуск 31 день", "labor_rules.pdf", 2, 0), 0.9)
    wrong = RetrievedChunk(Chunk("b", "Отпуск 31 день", "travel_policy.pdf", 1, 0), 0.8)
    timings = AnswerTimings(0.1, 0.2, 1.0)

    assert EvaluationResult(question, Answer("31 день", (correct,), timings), 1.4).passed()
    assert EvaluationResult(question, Answer("31 день", (wrong,), timings), 1.4).verdict() == (
        "Нет ожидаемого источника"
    )
    assert EvaluationResult(question, Answer("28 дней", (correct,), timings), 1.4).verdict() == (
        "Проверить ответ. Пропущено: 31"
    )
