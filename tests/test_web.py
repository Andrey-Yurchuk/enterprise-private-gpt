import pytest

from enterprise_gpt.application.prompts import REFUSAL_TEXT
from enterprise_gpt.domain.answer import Answer
from enterprise_gpt.domain.answer_timings import AnswerTimings
from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk
from enterprise_gpt.entrypoints.web import format_answer


@pytest.mark.parametrize("text", ["31 календарный день.", REFUSAL_TEXT])
def test_web_answer_renders_timings_and_sources(text: str) -> None:
    first = Chunk("a", "Отпуск", "labor_rules.pdf", 2, 0)
    second = Chunk("b", "График отпусков", "labor_rules.pdf", 2, 1)
    answer = Answer(
        text,
        (RetrievedChunk(first, 0.8), RetrievedChunk(second, 0.7)),
        AnswerTimings(0.1, 0.2, 3.0, 2.0, 0.5),
    )

    rendered = format_answer(answer)

    assert rendered.startswith(text)
    assert "чтение контекста 2.00 с" in rendered
    assert rendered.count("labor_rules.pdf, стр. 2") == int(text != REFUSAL_TEXT)
    assert ("сходство 0.800" in rendered) == (text != REFUSAL_TEXT)
