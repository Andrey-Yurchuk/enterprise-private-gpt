from pathlib import Path

import pytest

from enterprise_gpt.application.retrieval_metrics import (
    hit_rate,
    mean_reciprocal_rank,
    relevant_ranks,
)
from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk
from enterprise_gpt.entrypoints.retrieval_eval import load_questions


def test_source_and_answer_can_rank_differently() -> None:
    found = [
        RetrievedChunk(Chunk("a", "31 календарный день", "wrong.pdf", 1, 0), 0.9),
        RetrievedChunk(Chunk("b", "График отпусков", "rules.pdf", 1, 0), 0.8),
        RetrievedChunk(Chunk("c", "31 \n КАЛЕНДАРНЫЙ день", "rules.pdf", 2, 0), 0.7),
    ]

    assert relevant_ranks(found, ["rules.pdf"], ["31", "календарный день"]) == (2, 3)
    assert relevant_ranks(found[:2], ["rules.pdf"], ["31"]) == (2, None)
    assert relevant_ranks(found[:1], ["rules.pdf"], ["31"]) == (None, None)


def test_misses_are_included_in_the_denominator() -> None:
    ranks = [1, 2, 5, None]

    assert hit_rate(ranks, 1) == pytest.approx(0.25)
    assert hit_rate(ranks, 3) == pytest.approx(0.50)
    assert hit_rate(ranks, 5) == pytest.approx(0.75)
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 2 + 1 / 5) / 4)


def test_questions_without_sources_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "questions.yaml"
    path.write_text(
        "- id: recipe\n"
        "  type: out_of_base\n"
        "  question: Пирог?\n"
        "- id: vacation\n"
        "  type: conflict\n"
        "  question: Сколько дней отпуска?\n"
        "  expected_sources: [rules.pdf]\n"
        "  expected_facts: ['31']\n",
        encoding="utf-8",
    )

    assert [item["id"] for item in load_questions(path)] == ["vacation"]
