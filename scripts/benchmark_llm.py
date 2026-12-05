"""Измеряет скорость локальной Ollama на одном запросе для всех моделей."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from ollama import Client, ResponseError

PROMPT_PATH = Path(__file__).with_name("benchmark_llm_prompt.txt")
NANOSECONDS_PER_SECOND = 1_000_000_000
BYTES_PER_GIB = 1024**3


def rate(tokens: int | None, nanoseconds: int | None) -> str:
    if tokens is None or not nanoseconds:
        return "—"
    return f"{tokens * NANOSECONDS_PER_SECOND / nanoseconds:.1f}"


def benchmark(client: Client, model: str, prompt: str) -> tuple[str, str]:
    # Пустой запрос загружает модель без чтения тестового промпта.
    client.chat(model=model, keep_alive=0)
    client.chat(model=model, keep_alive="5m")

    answer: list[str] = []
    first_fragment: float | None = None
    started = perf_counter()
    for chunk in client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        think=False,
        options={"num_ctx": 4096, "num_predict": 160, "temperature": 0},
    ):
        if chunk.message.content:
            if first_fragment is None:
                first_fragment = perf_counter() - started
            answer.append(chunk.message.content)
        if chunk.done:
            total = perf_counter() - started
            break
    else:
        raise RuntimeError(f"{model} завершила поток без итоговых метрик")

    if first_fragment is None:
        raise RuntimeError(f"{model} вернула пустой ответ")

    size = next((entry.size for entry in client.ps().models if entry.model == chunk.model), None)
    model_size = f"{size / BYTES_PER_GIB:.2f}" if size is not None else "—"
    row = (
        f"| `{model}` | {chunk.prompt_eval_count} | "
        f"{rate(chunk.prompt_eval_count, chunk.prompt_eval_duration)} | "
        f"{chunk.eval_count} | {rate(chunk.eval_count, chunk.eval_duration)} | "
        f"{first_fragment:.2f} | {total:.2f} | {model_size} |"
    )
    return row, "".join(answer)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Теги предварительно скачанных моделей")
    parser.add_argument("--prompt", type=Path, default=PROMPT_PATH, help="Запрос в UTF-8")
    args = parser.parse_args()
    models = args.models or [os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")]
    try:
        prompt = args.prompt.read_text(encoding="utf-8").strip()
        if not prompt:
            parser.error("Файл с запросом пуст")
        client = Client(timeout=600)
        results = [(model, *benchmark(client, model, prompt)) for model in models]
    except (OSError, ResponseError, RuntimeError) as error:
        parser.exit(1, f"Ошибка замера Ollama: {error}\n")

    print("# Замер локальных моделей Ollama\n")
    print("Один запрос на модель после загрузки в память. Режим размышлений отключён.\n")
    print(
        "| Модель | Токенов во входе | Чтение, ток/с | Токенов в ответе | "
        "Генерация, ток/с | До первого фрагмента, с | Всего, с | Размер по Ollama, ГиБ |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, row, _ in results:
        print(row)
    for model, _, answer in results:
        print(f"\n## {model}\n\n{answer}")


if __name__ == "__main__":
    main()
