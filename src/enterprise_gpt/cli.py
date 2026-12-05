"""Команды индексации, поиска и ответа по базе знаний"""

import argparse
from contextlib import closing
from pathlib import Path

from ollama import ResponseError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from enterprise_gpt.adapters.embedding_model import build_embedder
from enterprise_gpt.adapters.qdrant_store import QdrantVectorStore
from enterprise_gpt.application.prompts import REFUSAL_TEXT
from enterprise_gpt.config import CHUNK_SIZE, COLLECTION_NAME, Settings
from enterprise_gpt.domain.answer import Answer
from enterprise_gpt.domain.chunk import Chunk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="Добавить фрагменты документов в Qdrant")
    search = commands.add_parser("search", help="Найти самые близкие к вопросу фрагменты")
    search.add_argument("question")
    search.add_argument("--top-k", type=int, default=5)
    ask = commands.add_parser("ask", help="Ответить на вопрос по найденным фрагментам")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=4)
    commands.add_parser("eval-retrieval", help="Измерить качество поиска")
    commands.add_parser("eval", help="Проверить ответы и сравнить значения Top-K")
    args = parser.parse_args()

    question_parser = {"search": search, "ask": ask}.get(args.command)
    if question_parser is not None:
        if not args.question.strip():
            question_parser.error("Вопрос должен содержать текст")
        if args.top_k < 1:
            question_parser.error("Значение --top-k должно быть положительным")

    try:
        settings = Settings()
        with closing(QdrantClient(url=settings.qdrant_url)) as client:
            if (
                question_parser is not None or args.command == "eval"
            ) and not client.collection_exists(COLLECTION_NAME):
                (question_parser or parser).error(
                    "Индекс ещё не создан. Сначала выполни команду ingest"
                )

            if args.command == "eval-retrieval":
                from enterprise_gpt.entrypoints.retrieval_eval import evaluate_retrieval

                print(evaluate_retrieval(client, _document_paths()))
            else:
                _run_command(args, QdrantVectorStore(client, COLLECTION_NAME), settings)
    except (
        OSError,
        ValueError,
        ResponseError,
        ResponseHandlingException,
        UnexpectedResponse,
    ) as error:
        parser.exit(1, f"Ошибка: {error}\n")


def _run_command(args: argparse.Namespace, store: QdrantVectorStore, settings: Settings) -> None:
    if args.command in {"ask", "eval"}:
        from enterprise_gpt.container import build_answer_question

        scenario = build_answer_question(settings, store)
        if args.command == "eval":
            from enterprise_gpt.entrypoints.rag_eval import run_evaluation

            run_evaluation(scenario, settings.ollama_model)
        else:
            _print_answer(scenario.execute(args.question, top_k=args.top_k))
        return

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
        print(f"[{rank}] {_source_label(chunk)} (сходство {result.score:.3f})\n{chunk.text}\n")


def _source_label(chunk: Chunk) -> str:
    return chunk.source if chunk.page is None else f"{chunk.source}, стр. {chunk.page}"


def _print_answer(answer: Answer) -> None:
    print(answer.text)
    if answer.sources and answer.text != REFUSAL_TEXT:
        print("\nИсточники контекста")
        sources = dict.fromkeys(_source_label(item.chunk) for item in answer.sources)
        for source in sources:
            print(f"- {source}")
    timings = answer.timings
    stages = [
        f"эмбеддинг вопроса {timings.embedding_seconds:.2f} с",
        f"поиск {timings.search_seconds:.2f} с",
        f"Ollama {timings.llm_seconds:.2f} с",
    ]
    if timings.prefill_seconds is not None:
        stages.append(f"чтение промпта {timings.prefill_seconds:.2f} с")
    if timings.decode_seconds is not None:
        stages.append(f"генерация {timings.decode_seconds:.2f} с")
    print("\nВремя — " + ", ".join(stages))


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
