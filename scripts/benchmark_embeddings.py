"""Измеряет время и пиковую память эмбеддера на корпусе регламентов."""

import argparse
from math import sumprod
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

from enterprise_gpt.adapters.file_document_loader import FileDocumentLoader
from enterprise_gpt.adapters.langchain_text_splitter import LangChainTextSplitter
from enterprise_gpt.adapters.sentence_transformer_embedder import SentenceTransformerEmbedder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Имя модели в Hugging Face или путь к локальной копии")
    parser.add_argument("--query-prompt", help="Имя префикса для запросов из карточки модели")
    parser.add_argument("--document-prompt", help="Имя префикса для документов из карточки модели")
    parser.add_argument("--documents", type=Path, default=Path("data/documents"))
    parser.add_argument(
        "--text-only", action="store_true", help="Только текст для EmbeddingGemma 2"
    )
    parser.add_argument("--local-files-only", action="store_true", help="Использовать кэш без сети")
    args = parser.parse_args()

    loader = FileDocumentLoader()
    splitter = LangChainTextSplitter()
    paths = sorted(path for path in args.documents.iterdir() if path.is_file())
    documents = (document for path in paths for document in loader.load(path))
    texts = [chunk.text for document in documents for chunk in splitter.split(document)]
    if not texts:
        parser.error("В каталоге нет текста для замера")

    start = perf_counter()
    embedder = SentenceTransformerEmbedder(
        args.model,
        query_prompt_name=args.query_prompt,
        document_prompt_name=args.document_prompt,
        config_kwargs={"vision_config": None, "audio_config": None} if args.text_only else None,
        local_files_only=args.local_files_only,
    )
    load_seconds = perf_counter() - start

    start = perf_counter()
    vectors = embedder.embed_documents(texts)
    documents_seconds = perf_counter() - start

    start = perf_counter()
    query = embedder.embed_query("отпуск")
    query_seconds = perf_counter() - start
    unrelated_text = "настройка офисного принтера"
    related, unrelated = embedder.embed_documents(["ежегодный оплачиваемый отдых", unrelated_text])

    # В Linux ru_maxrss — пиковая резидентная память процесса в КиБ
    peak_mib = getrusage(RUSAGE_SELF).ru_maxrss / 1024
    print("| Модель | Размерность | Загрузка, с | Чанков | Документы, с | Запрос, с | Пик, МиБ |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| `{args.model}` | {len(vectors[0])} | {load_seconds:.2f} | {len(texts)} | "
        f"{documents_seconds:.2f} | {query_seconds:.3f} | {peak_mib:.0f} |"
    )
    print(f"\n- «отпуск» ↔ «ежегодный оплачиваемый отдых» — {sumprod(query, related):.3f}")
    print(f"- «отпуск» ↔ «{unrelated_text}» — {sumprod(query, unrelated):.3f}")


if __name__ == "__main__":
    main()
