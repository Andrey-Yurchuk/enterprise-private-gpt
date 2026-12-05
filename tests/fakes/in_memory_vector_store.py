from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk


class InMemoryVectorStore:
    def __init__(self, results: list[RetrievedChunk] | None = None) -> None:
        self.results = results or []
        self.entries: dict[str, tuple[Chunk, list[float]]] = {}
        self.searches: list[tuple[list[float], int]] = []

    def upsert(self, entries: list[tuple[Chunk, list[float]]]) -> None:
        for chunk, vector in entries:
            self.entries[chunk.id] = (chunk, vector)

    def search(self, vector: list[float], *, top_k: int) -> list[RetrievedChunk]:
        self.searches.append((vector, top_k))
        return self.results[:top_k]

    def recreate(self, vector_size: int) -> None:
        self.entries.clear()
