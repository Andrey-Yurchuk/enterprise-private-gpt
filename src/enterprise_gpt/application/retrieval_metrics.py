from collections.abc import Sequence
from math import fsum

from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def relevant_ranks(
    found: Sequence[RetrievedChunk], expected_sources: Sequence[str], expected_facts: Sequence[str]
) -> tuple[int | None, int | None]:
    """Возвращает позиции первого нужного файла и первого фрагмента с ответом."""
    source_rank = None
    facts = [_normalize(fact) for fact in expected_facts]
    for rank, result in enumerate(found, start=1):
        if result.chunk.source not in expected_sources:
            continue
        if source_rank is None:
            source_rank = rank
        text = _normalize(result.chunk.text)
        if all(fact in text for fact in facts):
            return source_rank, rank
    return source_rank, None


def hit_rate(ranks: Sequence[int | None], top_k: int) -> float:
    return sum(rank is not None and rank <= top_k for rank in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    return fsum(0.0 if rank is None else 1 / rank for rank in ranks) / len(ranks)
