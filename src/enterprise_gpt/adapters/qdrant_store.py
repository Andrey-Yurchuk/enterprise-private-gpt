from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk


class QdrantVectorStore:
    """Хранит векторы и исходные фрагменты в одной коллекции Qdrant."""

    def __init__(self, client: QdrantClient, collection_name: str) -> None:
        self._client = client
        self._collection = collection_name

    def upsert(self, entries: list[tuple[Chunk, list[float]]]) -> None:
        if not entries:
            return
        vector_size = len(entries[0][1])
        if vector_size == 0 or any(len(vector) != vector_size for _, vector in entries):
            raise ValueError("Векторы должны быть непустыми и одинаковой размерности")

        points = [
            models.PointStruct(
                id=chunk.id,
                vector=vector,
                payload={
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk, vector in entries
        ]
        self._ensure_collection(vector_size)
        self._client.upsert(self._collection, points=points, wait=True)

    def search(self, vector: list[float], *, top_k: int) -> list[RetrievedChunk]:
        response = self._client.query_points(
            self._collection, query=vector, limit=top_k, with_payload=True
        )
        found: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            chunk = Chunk(
                id=str(point.id),
                text=payload["text"],
                source=payload["source"],
                page=payload.get("page"),
                chunk_index=payload["chunk_index"],
            )
            found.append(RetrievedChunk(chunk=chunk, score=point.score))
        return found

    def recreate(self, vector_size: int) -> None:
        """Явно удаляет прежние данные и создаёт пустую коллекцию."""
        if vector_size < 1:
            raise ValueError("Размерность вектора должна быть положительной")
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._create_collection(vector_size)

    def _create_collection(self, vector_size: int) -> None:
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

    def _ensure_collection(self, vector_size: int) -> None:
        if not self._client.collection_exists(self._collection):
            try:
                self._create_collection(vector_size)
            except UnexpectedResponse:
                # Параллельная индексация могла создать коллекцию после нашей проверки
                if not self._client.collection_exists(self._collection):
                    raise

        vectors = self._client.get_collection(self._collection).config.params.vectors
        if not isinstance(vectors, models.VectorParams) or (
            vectors.size != vector_size or vectors.distance != models.Distance.COSINE
        ):
            raise ValueError(f"Несовместимые параметры векторов в коллекции {self._collection}")
