from collections.abc import Iterator

from ollama import ChatResponse, Client

from enterprise_gpt.domain.generation import Generation

NANOSECONDS_PER_SECOND = 1_000_000_000
MODEL_OPTIONS = {"num_ctx": 8192, "num_predict": 400, "temperature": 0.1}


class OllamaLLM:
    """Получает ответ локальной модели и время чтения промпта и генерации."""

    def __init__(self, client: Client, model: str) -> None:
        self._client = client
        self._model = model

    def generate(self, *, system: str, user: str) -> Generation:
        response = self._client.chat(
            model=self._model,
            messages=_messages(system, user),
            stream=False,
            think=False,
            options=MODEL_OPTIONS,
        )
        return _generation(response, response.message.content or "")

    def stream(self, *, system: str, user: str) -> Iterator[Generation]:
        responses = self._client.chat(
            model=self._model,
            messages=_messages(system, user),
            stream=True,
            think=False,
            options=MODEL_OPTIONS,
        )
        text = ""
        for response in responses:
            fragment = response.message.content or ""
            text += fragment
            if response.done:
                yield _generation(response, text)
                return
            if fragment and text.strip():
                yield Generation(text)
        raise ValueError("Ollama закрыла поток до окончания ответа")


def _messages(system: str, user: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _generation(response: ChatResponse, text: str) -> Generation:
    text = text.strip()
    if not text:
        raise ValueError("Ollama вернула пустой ответ")
    return Generation(
        text=text,
        prefill_seconds=_seconds(response.prompt_eval_duration),
        decode_seconds=_seconds(response.eval_duration),
    )


def _seconds(duration_ns: int | None) -> float | None:
    return None if duration_ns is None else duration_ns / NANOSECONDS_PER_SECOND
