from collections.abc import Generator
from time import perf_counter

from enterprise_gpt.application.ports.embedder import Embedder
from enterprise_gpt.application.ports.llm import LLM
from enterprise_gpt.application.ports.vector_store import VectorStore
from enterprise_gpt.application.prompts import build_system_prompt
from enterprise_gpt.domain.answer import Answer
from enterprise_gpt.domain.answer_timings import AnswerTimings


class AnswerQuestion:
    """Ищет источники для вопроса и передаёт их модели."""

    def __init__(self, embedder: Embedder, store: VectorStore, llm: LLM) -> None:
        self._embedder = embedder
        self._store = store
        self._llm = llm

    def execute(self, question: str, *, top_k: int) -> Answer:
        return next(self._answers(question, top_k=top_k, stream=False))

    def stream(self, question: str, *, top_k: int) -> Generator[Answer, None, None]:
        return self._answers(question, top_k=top_k, stream=True)

    def _answers(self, question: str, *, top_k: int, stream: bool) -> Generator[Answer, None, None]:
        question = question.strip()
        if not question:
            raise ValueError("Вопрос должен содержать текст")
        if top_k < 1:
            raise ValueError("top_k должен быть положительным")

        started = perf_counter()
        query_vector = self._embedder.embed_query(question)
        embedded = perf_counter()
        found = self._store.search(query_vector, top_k=top_k)
        searched = perf_counter()
        system_prompt = build_system_prompt(found)
        generation_started = perf_counter()
        generations = (
            self._llm.stream(system=system_prompt, user=question)
            if stream
            else (self._llm.generate(system=system_prompt, user=question),)
        )
        sources = tuple(found)
        for generation in generations:
            yield Answer(
                text=generation.text,
                sources=sources,
                timings=AnswerTimings(
                    embedding_seconds=embedded - started,
                    search_seconds=searched - embedded,
                    llm_seconds=perf_counter() - generation_started,
                    prefill_seconds=generation.prefill_seconds,
                    decode_seconds=generation.decode_seconds,
                ),
            )
