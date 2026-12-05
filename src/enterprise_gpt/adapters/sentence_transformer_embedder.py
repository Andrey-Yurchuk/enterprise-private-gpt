from typing import TYPE_CHECKING, cast

from sentence_transformers import SentenceTransformer

if TYPE_CHECKING:
    from numpy import ndarray


class SentenceTransformerEmbedder:
    """Строит нормализованные векторы для поисковых запросов и документов."""

    def __init__(
        self,
        model_name: str,
        *,
        query_prompt_name: str | None = None,
        document_prompt_name: str | None = None,
        config_kwargs: dict[str, object] | None = None,
        local_files_only: bool = False,
    ) -> None:
        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            local_files_only=local_files_only,
            model_kwargs={"use_safetensors": True},
            config_kwargs=config_kwargs,
        )
        self._query_prompt_name = query_prompt_name
        self._document_prompt_name = document_prompt_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._encode(texts, self._document_prompt_name)

    def embed_query(self, text: str) -> list[float]:
        [vector] = self._encode([text], self._query_prompt_name)
        return vector

    def _encode(self, texts: list[str], prompt_name: str | None) -> list[list[float]]:
        # Пустой префикс явно отключает префикс по умолчанию из настроек модели
        embeddings = self._model.encode(
            texts,
            prompt_name=prompt_name,
            prompt="" if prompt_name is None else None,
            batch_size=16,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return cast("list[list[float]]", cast("ndarray", embeddings).tolist())
