from typing import Protocol

from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk


class VectorStore(Protocol):
    def upsert(self, entries: list[tuple[Chunk, list[float]]]) -> None: ...

    def search(self, vector: list[float], *, top_k: int) -> list[RetrievedChunk]: ...

    def recreate(self, vector_size: int) -> None: ...
