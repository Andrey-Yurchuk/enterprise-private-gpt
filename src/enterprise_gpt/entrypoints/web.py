"""Локальный чат по корпоративным регламентам."""

import logging
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import gradio as gr
from ollama import ResponseError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from enterprise_gpt.adapters.qdrant_store import QdrantVectorStore
from enterprise_gpt.application.answer_question import AnswerQuestion
from enterprise_gpt.application.prompts import REFUSAL_TEXT
from enterprise_gpt.config import COLLECTION_NAME, Settings
from enterprise_gpt.container import build_answer_question
from enterprise_gpt.domain.answer import Answer

LOGGER = logging.getLogger(__name__)
DEFAULT_TOP_K = 4
CSS_PATH = Path(__file__).with_name("web.css")


def build_chat(scenario: AnswerQuestion) -> gr.Blocks:
    def respond(message: str, _history: list[dict[str, object]], top_k: float) -> Iterator[str]:
        yield "Ищу фрагменты в регламентах и готовлю ответ…"
        answer = None
        try:
            with closing(scenario.stream(message, top_k=int(top_k))) as stream:
                for answer in stream:
                    yield answer.text
        except (
            OSError,
            ValueError,
            ResponseError,
            ResponseHandlingException,
            UnexpectedResponse,
        ) as error:
            LOGGER.warning("Запрос к локальному RAG завершился ошибкой: %s", error)
            raise gr.Error("Нет ответа от RAG. Проверь индекс Qdrant и сервис Ollama.") from error
        if answer is not None:
            yield format_answer(answer)

    with (
        gr.Blocks(title="Северный Маяк · Корпоративный помощник", analytics_enabled=False) as demo,
        gr.Column(elem_id="retro-window"),
    ):
        gr.Markdown(
            "# Северный Маяк\nЧат по корпоративным регламентам",
            elem_id="chat-header",
        )
        top_k = gr.Slider(
            minimum=1,
            maximum=10,
            value=DEFAULT_TOP_K,
            step=1,
            label="Фрагментов для поиска (Top-K)",
            elem_id="top-k",
        )
        chatbot = gr.Chatbot(
            show_label=False,
            height=420,
            layout="bubble",
            elem_id="chat-transcript",
            placeholder="Задай вопрос о работе, поездках или льготах.",
            feedback_options=[],
            buttons=["copy"],
        )
        textbox = gr.Textbox(
            label="Вопрос по регламентам",
            placeholder="Введите вопрос",
            show_label=False,
            submit_btn="Отправить",
            stop_btn="Остановить",
            elem_id="chat-input",
            render=False,
        )
        gr.ChatInterface(
            fn=respond,
            chatbot=chatbot,
            textbox=textbox,
            additional_inputs=[top_k],
            concurrency_limit=1,
            autofocus=False,
            fill_height=False,
            analytics_enabled=False,
            api_visibility="private",
        )
    return demo


def format_answer(answer: Answer) -> str:
    sections = [answer.text]
    if answer.sources and answer.text != REFUSAL_TEXT:
        sources: dict[str, float] = {}
        for item in answer.sources:
            chunk = item.chunk
            label = chunk.source if chunk.page is None else f"{chunk.source}, стр. {chunk.page}"
            sources.setdefault(label, item.score)
        lines = [f"- {label} · сходство {score:.3f}" for label, score in sources.items()]
        sections.append("**Источники контекста**\n\n" + "\n".join(lines))

    timings = answer.timings
    stages = [
        f"эмбеддинг {timings.embedding_seconds:.2f} с",
        f"поиск {timings.search_seconds:.2f} с",
        f"Ollama {timings.llm_seconds:.2f} с",
    ]
    if timings.prefill_seconds is not None:
        stages.append(f"чтение контекста {timings.prefill_seconds:.2f} с")
    if timings.decode_seconds is not None:
        stages.append(f"генерация {timings.decode_seconds:.2f} с")
    sections.append("**Время** · " + " · ".join(stages))
    return "\n\n".join(sections)


def main() -> None:
    settings = Settings()
    with closing(QdrantClient(url=settings.qdrant_url)) as client:
        store = QdrantVectorStore(client, COLLECTION_NAME)
        scenario = build_answer_question(settings, store, local_files_only=True)
        demo = build_chat(scenario)
        theme = gr.themes.Base(
            primary_hue="blue",
            neutral_hue="slate",
            font=["Tahoma", "Verdana", "system-ui", "sans-serif"],
            font_mono=["Courier New", "monospace"],
        )
        demo.queue(default_concurrency_limit=1).launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            footer_links=[],
            theme=theme,
            css_paths=CSS_PATH,
        )


if __name__ == "__main__":
    main()
