from contextlib import closing
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from enterprise_gpt.adapters.qdrant_store import QdrantVectorStore
from enterprise_gpt.domain.chunk import Chunk


def test_qdrant_search_preserves_metadata_and_upsert_replaces_existing_chunk() -> None:
    pdf = Chunk("00000000-0000-0000-0000-000000000001", "Отпуск", "labor_rules.pdf", 2, 0)
    faq = Chunk("00000000-0000-0000-0000-000000000002", "Принтер", "it_faq.txt", None, 0)

    with closing(QdrantClient(":memory:")) as client:
        store = QdrantVectorStore(client, "regulations")
        store.upsert([(pdf, [1.0, 0.0]), (faq, [0.0, 1.0])])
        updated_pdf = replace(pdf, text="Отпуск длится 31 день")
        store.upsert([(updated_pdf, [1.0, 0.0])])

        assert client.count("regulations", exact=True).count == 2
        [result] = store.search([1.0, 0.0], top_k=1)
        assert result.chunk == updated_pdf
        assert result.score == pytest.approx(1.0)
        [result] = store.search([0.0, 1.0], top_k=1)
        assert result.chunk == faq


def test_qdrant_rejects_vectors_incompatible_with_an_existing_collection() -> None:
    chunk = Chunk("00000000-0000-0000-0000-000000000001", "Отпуск", "labor_rules.pdf", 2, 0)

    with closing(QdrantClient(":memory:")) as client:
        store = QdrantVectorStore(client, "regulations")
        store.upsert([(chunk, [1.0, 0.0])])

        with pytest.raises(ValueError, match="Несовместимые параметры"):
            store.upsert([(chunk, [1.0])])

        [result] = store.search([1.0, 0.0], top_k=1)
        assert result.chunk == chunk
