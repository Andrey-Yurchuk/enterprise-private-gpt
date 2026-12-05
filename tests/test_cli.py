import pytest

from enterprise_gpt.application.prompts import REFUSAL_TEXT
from enterprise_gpt.cli import _print_answer
from enterprise_gpt.domain.answer import Answer
from enterprise_gpt.domain.answer_timings import AnswerTimings
from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk


@pytest.mark.parametrize("text", ["31 календарный день.", REFUSAL_TEXT])
def test_cli_displays_sources_only_for_an_answer(
    capsys: pytest.CaptureFixture[str], text: str
) -> None:
    chunk = Chunk("chunk", "Ежегодный отпуск", "labor_rules.pdf", 2, 0)
    answer = Answer(text, (RetrievedChunk(chunk, 0.8),), AnswerTimings(0.1, 0.2, 3.0))

    _print_answer(answer)

    output = capsys.readouterr().out
    assert output.splitlines()[0] == text
    assert ("labor_rules.pdf, стр. 2" in output) == (text != REFUSAL_TEXT)
    assert "Ollama 3.00 с" in output
