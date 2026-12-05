from unittest.mock import patch

import numpy as np

from enterprise_gpt.adapters import sentence_transformer_embedder
from enterprise_gpt.adapters.sentence_transformer_embedder import SentenceTransformerEmbedder


def test_query_and_documents_use_distinct_prompts() -> None:
    with patch.object(sentence_transformer_embedder, "SentenceTransformer") as model:
        model.return_value.encode.side_effect = [np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])]
        embedder = SentenceTransformerEmbedder(
            "deepvk/USER2-base",
            query_prompt_name="search_query",
            document_prompt_name="search_document",
            local_files_only=True,
        )

        assert embedder.embed_query("отпуск") == [1.0, 0.0]
        assert embedder.embed_documents(["регламент отпусков"]) == [[0.0, 1.0]]

    model.assert_called_once_with(
        "deepvk/USER2-base",
        device="cpu",
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
        config_kwargs=None,
    )
    query_call, document_call = model.return_value.encode.call_args_list
    assert query_call.args == (["отпуск"],)
    assert query_call.kwargs["prompt_name"] == "search_query"
    assert document_call.args == (["регламент отпусков"],)
    assert document_call.kwargs["prompt_name"] == "search_document"
    assert all(call.kwargs["normalize_embeddings"] for call in (query_call, document_call))


def test_documents_can_disable_model_default_prompt_and_skip_empty_input() -> None:
    with patch.object(sentence_transformer_embedder, "SentenceTransformer") as model:
        model.return_value.encode.return_value = np.array([[1.0]])
        embedder = SentenceTransformerEmbedder(
            "Qwen/Qwen3-Embedding-0.6B", query_prompt_name="query"
        )

        assert embedder.embed_documents([]) == []
        model.return_value.encode.assert_not_called()
        assert embedder.embed_documents(["текст"]) == [[1.0]]

    assert model.return_value.encode.call_args.kwargs["prompt_name"] is None
    assert model.return_value.encode.call_args.kwargs["prompt"] == ""
