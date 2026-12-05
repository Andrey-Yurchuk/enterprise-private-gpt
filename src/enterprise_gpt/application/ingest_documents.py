from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from enterprise_gpt.application.ingest_stats import IngestStats
from enterprise_gpt.application.ports.document_loader import DocumentLoader
from enterprise_gpt.application.ports.embedder import Embedder
from enterprise_gpt.application.ports.text_splitter import TextSplitter
from enterprise_gpt.application.ports.vector_store import VectorStore
from enterprise_gpt.domain.chunk import Chunk


class IngestDocuments:
    """Читает файлы, нарезает их и добавляет фрагменты с векторами в индекс."""

    def __init__(
        self,
        loader: DocumentLoader,
        splitter: TextSplitter,
        embedder: Embedder,
        store: VectorStore,
        *,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Размер батча должен быть положительным")
        self._loader = loader
        self._splitter = splitter
        self._embedder = embedder
        self._store = store
        self._batch_size = batch_size

    def execute(self, paths: Sequence[Path]) -> IngestStats:
        started = perf_counter()
        pages = 0
        chunks: list[Chunk] = []
        for path in paths:
            for document in self._loader.load(path):
                if document.page is not None:
                    pages += 1
                chunks.extend(self._splitter.split(document))

        entries: list[tuple[Chunk, list[float]]] = []
        for start in range(0, len(chunks), self._batch_size):
            batch = chunks[start : start + self._batch_size]
            vectors = self._embedder.embed_documents([chunk.text for chunk in batch])
            if len(vectors) != len(batch):
                raise ValueError("Эмбеддер должен вернуть по одному вектору на фрагмент")
            entries.extend(zip(batch, vectors, strict=True))

        # Обновляем индекс после того, как готовы векторы всех батчей
        if entries:
            self._store.upsert(entries)

        return IngestStats(len(paths), pages, len(chunks), perf_counter() - started)
