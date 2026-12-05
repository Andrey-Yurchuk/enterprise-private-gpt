"""Настройки USER2-base для поиска по регламентам"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from enterprise_gpt.adapters.sentence_transformer_embedder import SentenceTransformerEmbedder

EMBEDDING_MODEL = "deepvk/USER2-base"


def build_embedder(*, local_files_only: bool = False) -> "SentenceTransformerEmbedder":
    from enterprise_gpt.adapters.sentence_transformer_embedder import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(
        EMBEDDING_MODEL,
        query_prompt_name="search_query",
        document_prompt_name="search_document",
        local_files_only=local_files_only,
    )
