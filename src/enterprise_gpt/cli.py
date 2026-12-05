"""Команды индексации и проверки поиска по базе знаний."""

import argparse
import os
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from enterprise_gpt.adapters.embedding_model import EMBEDDING_MODEL, build_embedder
from enterprise_gpt.adapters.qdrant_store import QdrantVectorStore

CHUNK_SIZE = 800
COLLECTION_NAME = f"kb__{EMBEDDING_MODEL.rsplit('/', 1)[-1].lower()}__{CHUNK_SIZE}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="Добавить фрагменты документов в Qdrant")
    search = commands.add_parser("search", help="Найти самые близкие к вопросу фрагменты")
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=5)
    commands.add_parser("eval-retrieval", help="Измерить качество поиска")
    args = parser.parse_args()

    if args.command == "search":
        if not args.question.strip():
            search.error("Вопрос должен содержать текст")
        if args.top_k < 1:
            search.error("Значение --top-k должно быть положительным")

    client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"))
    try:
        if args.command == "search" and not client.collection_exists(COLLECTION_NAME):
            search.error("Индекс ещё не создан. Сначала выполни команду ingest")

        if args.command == "eval-retrieval":
            from enterprise_gpt.entrypoints.retrieval_eval import evaluate_retrieval

            print(evaluate_retrieval(client, _document_paths()))
        else:
            _run_command(args, QdrantVectorStore(client, COLLECTION_NAME))
    except (OSError, ValueError, ResponseHandlingException, UnexpectedResponse) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    finally:
        client.close()


def _run_command(args: argparse.Namespace, store: QdrantVectorStore) -> None:
    # Загружаем тяжёлые зависимости только после разбора команды и её параметров
    from enterprise_gpt.adapters.file_document_loader import FileDocumentLoader
    from enterprise_gpt.adapters.langchain_text_splitter import LangChainTextSplitter
    from enterprise_gpt.application.ingest_documents import IngestDocuments

    embedder = build_embedder()
    if args.command == "ingest":
        loader = FileDocumentLoader()
        splitter = LangChainTextSplitter(chunk_size=CHUNK_SIZE)
        stats = IngestDocuments(loader, splitter, embedder, store).execute(_document_paths())
        if not stats.chunks:
            raise ValueError("В документах нет текста для индексации")
        print(f"Коллекция: {COLLECTION_NAME}")
        print(
            f"Файлов: {stats.files}, страниц PDF: {stats.pages}, "
            f"фрагментов: {stats.chunks}, время: {stats.elapsed_seconds:.2f} с"
        )
        return

    vector = embedder.embed_query(args.question.strip())
    found = store.search(vector, top_k=args.top_k)
    if not found:
        print("Фрагменты не найдены")
    for rank, result in enumerate(found, start=1):
        chunk = result.chunk
        source = chunk.source if chunk.page is None else f"{chunk.source}, стр. {chunk.page}"
        print(f"[{rank}] {source} (сходство {result.score:.3f})\n{chunk.text}\n")


def _document_paths() -> list[Path]:
    directory = Path("data/documents")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".txt"}
    )
    if not paths:
        raise ValueError(f"В каталоге {directory} нет файлов PDF, MD или TXT")
    return paths


if __name__ == "__main__":
    main()
