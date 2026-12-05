"""Сравнивает выдачу Qdrant на вопросах с известными источниками"""

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import TypedDict, cast
from uuid import uuid4

import yaml
from qdrant_client import QdrantClient

from enterprise_gpt.adapters.embedding_model import EMBEDDING_MODEL, build_embedder
from enterprise_gpt.adapters.file_document_loader import FileDocumentLoader
from enterprise_gpt.adapters.langchain_text_splitter import LangChainTextSplitter
from enterprise_gpt.adapters.qdrant_store import QdrantVectorStore
from enterprise_gpt.application.ingest_documents import IngestDocuments
from enterprise_gpt.application.retrieval_metrics import (
    hit_rate,
    mean_reciprocal_rank,
    relevant_ranks,
)

TOP_K = (1, 3, 5)
CHUNK_SIZES = (500, 800, 1200)
CHUNK_OVERLAP = 120


class RetrievalQuestion(TypedDict):
    id: str
    type: str
    question: str
    expected_sources: list[str]
    expected_facts: list[str]


def load_questions(path: Path) -> list[RetrievalQuestion]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Ошибка чтения YAML {path}: {error}") from error
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise ValueError(f"В {path} должен быть список вопросов")

    questions = [item for item in data if item.get("type") in ("in_base", "conflict")]
    if not questions:
        raise ValueError(f"В {path} нет вопросов с эталонными источниками")
    for item in questions:
        for key in ("id", "question"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"У эталонного вопроса в {path} отсутствует поле {key}")
        for key in ("expected_sources", "expected_facts"):
            value = item.get(key)
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(entry, str) and entry.strip() for entry in value)
            ):
                raise ValueError(f"Вопрос {item['id']} должен содержать непустой список {key}")
    return cast("list[RetrievalQuestion]", questions)


def evaluate_retrieval(client: QdrantClient, paths: Sequence[Path]) -> str:
    questions = load_questions(Path("eval/questions.yaml"))
    loader = FileDocumentLoader()
    rows = [
        "# Оценка поиска по регламентам",
        "",
        f"Эталонных вопросов: {len(questions)}. Перекрытие: {CHUNK_OVERLAP} символов.",
        "Hit@K — доля вопросов, для которых нужный файл появился в первых K результатах.",
        "MRR@5 — среднее обратное место нужного файла, с нулём при промахе.",
        "Факты@K требует, чтобы один фрагмент из нужного файла содержал все эталонные факты.",
        "Время поиска учитывает запрос в Qdrant для готового вектора.",
        "",
        "| Модель | Размер | Чанки | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Факты@1 | "
        "Факты@3 | Факты@5 | Индексация, с | Поиск, мс |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    misses: list[str] = []
    embedder = build_embedder(local_files_only=True)
    query_vectors = [embedder.embed_query(item["question"]) for item in questions]
    for size in CHUNK_SIZES:
        collection_name = f"retrieval_eval__{uuid4().hex}"
        store = QdrantVectorStore(client, collection_name)
        splitter = LangChainTextSplitter(chunk_size=size, chunk_overlap=CHUNK_OVERLAP)
        try:
            stats = IngestDocuments(loader, splitter, embedder, store).execute(paths)
            if not stats.chunks:
                raise ValueError("В документах нет текста для оценки поиска")
            started = perf_counter()
            results = [store.search(vector, top_k=max(TOP_K)) for vector in query_vectors]
            search_ms = 1000 * (perf_counter() - started) / len(questions)
        finally:
            if client.collection_exists(collection_name):
                client.delete_collection(collection_name)

        source_ranks: list[int | None] = []
        fact_ranks: list[int | None] = []
        for item, found in zip(questions, results, strict=True):
            source_rank, fact_rank = relevant_ranks(
                found, item["expected_sources"], item["expected_facts"]
            )
            source_ranks.append(source_rank)
            fact_ranks.append(fact_rank)
        hit_columns = " | ".join(f"{hit_rate(source_ranks, k):.1%}" for k in TOP_K)
        fact_columns = " | ".join(f"{hit_rate(fact_ranks, k):.1%}" for k in TOP_K)
        rows.append(
            f"| `{EMBEDDING_MODEL}` | {size} | {stats.chunks} | {hit_columns} | "
            f"{mean_reciprocal_rank(source_ranks):.3f} | {fact_columns} | "
            f"{stats.elapsed_seconds:.2f} | {search_ms:.2f} |"
        )
        missed = [item["id"] for item, rank in zip(questions, fact_ranks, strict=True) if rank != 1]
        if missed:
            misses.append(f"- `{EMBEDDING_MODEL}`, {size} символов — {', '.join(missed)}.")

    if misses:
        rows.extend(["", "## Промахи по содержанию первого фрагмента", "", *misses])
    return "\n".join(rows)
