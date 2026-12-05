from pathlib import Path

import pytest

from enterprise_gpt.application.answer_question import AnswerQuestion
from enterprise_gpt.application.ingest_documents import IngestDocuments
from enterprise_gpt.application.prompts import REFUSAL_TEXT
from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.document import Document
from enterprise_gpt.domain.generation import Generation
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk
from tests.fakes.fake_document_loader import FakeDocumentLoader
from tests.fakes.fake_embedder import FakeEmbedder
from tests.fakes.fake_llm import FakeLLM
from tests.fakes.fake_text_splitter import FakeTextSplitter
from tests.fakes.in_memory_vector_store import InMemoryVectorStore
from tests.fakes.incomplete_embedder import IncompleteEmbedder


def test_ingest_embeds_in_batches_and_preserves_page_metadata() -> None:
    regulations = Path("labor_rules.pdf")
    faq = Path("it_faq.txt")
    loader = FakeDocumentLoader(
        {
            regulations: [
                Document("График работы", regulations.name, 1),
                Document("Отпуск", regulations.name, 2),
            ],
            faq: [Document("Подключение к VPN", faq.name)],
        }
    )
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    ingest = IngestDocuments(loader, FakeTextSplitter(), embedder, store, batch_size=2)

    stats = ingest.execute([regulations, faq])

    assert embedder.document_batches == [["График работы", "Отпуск"], ["Подключение к VPN"]]
    assert (stats.files, stats.pages, stats.chunks) == (2, 2, 3)
    assert stats.elapsed_seconds >= 0
    assert [(chunk.source, chunk.page, vector) for chunk, vector in store.entries.values()] == [
        ("labor_rules.pdf", 1, [13.0]),
        ("labor_rules.pdf", 2, [6.0]),
        ("it_faq.txt", None, [17.0]),
    ]

    ingest.execute([regulations, faq])
    assert len(store.entries) == 3


def test_ingest_leaves_index_untouched_when_a_batch_is_incomplete() -> None:
    path = Path("labor_rules.pdf")
    loader = FakeDocumentLoader(
        {path: [Document("График", path.name, 1), Document("Отпуск", path.name, 2)]}
    )
    store = InMemoryVectorStore()
    existing = Chunk("existing", "Сохранённый текст", "it_faq.txt", None, 0)
    store.upsert([(existing, [1.0])])
    ingest = IngestDocuments(loader, FakeTextSplitter(), IncompleteEmbedder(), store, batch_size=1)

    with pytest.raises(ValueError, match="по одному вектору"):
        ingest.execute([path])

    assert store.entries == {"existing": (existing, [1.0])}


def test_answer_passes_top_k_context_and_uses_retrieved_sources() -> None:
    question = "Сколько дней длится отпуск?"
    found = RetrievedChunk(Chunk("a", "Отпуск длится 31 день.", "labor_rules.pdf", 2, 0), 0.9)
    ignored = RetrievedChunk(Chunk("b", "Правила командировок.", "travel_policy.pdf", 1, 0), 0.3)
    embedder = FakeEmbedder()
    store = InMemoryVectorStore([found, ignored])
    llm = FakeLLM(
        Generation("31 день (см. выдуманный.pdf)", prefill_seconds=2.0, decode_seconds=1.0)
    )

    answer = AnswerQuestion(embedder, store, llm).execute(question, top_k=1)

    assert embedder.questions == [question]
    assert store.searches == [([1.0], 1)]
    [(system, user)] = llm.calls
    assert user == question
    assert "[1] Источник: labor_rules.pdf, стр. 2\nОтпуск длится 31 день." in system
    assert "Правила командировок." not in system
    assert answer.text == "31 день (см. выдуманный.pdf)"
    assert answer.sources == (found,)
    assert (answer.timings.prefill_seconds, answer.timings.decode_seconds) == (2.0, 1.0)


def test_answer_instructs_llm_to_refuse_when_search_is_empty() -> None:
    llm = FakeLLM(Generation(REFUSAL_TEXT))

    answer = AnswerQuestion(FakeEmbedder(), InMemoryVectorStore(), llm).execute(
        "Как испечь пирог?", top_k=4
    )

    [(system, _)] = llm.calls
    assert REFUSAL_TEXT in system
    assert "<context>\n\n</context>" in system
    assert answer.sources == ()
    assert answer.text == REFUSAL_TEXT
