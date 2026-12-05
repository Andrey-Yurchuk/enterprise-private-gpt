from ollama import Client

from enterprise_gpt.domain.generation import Generation

NANOSECONDS_PER_SECOND = 1_000_000_000


class OllamaLLM:
    """Получает ответ локальной модели и время чтения промпта и генерации."""

    def __init__(self, client: Client, model: str) -> None:
        self._client = client
        self._model = model

    def generate(self, *, system: str, user: str) -> Generation:
        response = self._client.chat(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=False,
            think=False,
            options={"num_ctx": 8192, "num_predict": 400, "temperature": 0.1},
        )
        text = (response.message.content or "").strip()
        if not text:
            raise ValueError("Ollama вернула пустой ответ")
        return Generation(
            text=text,
            prefill_seconds=_seconds(response.prompt_eval_duration),
            decode_seconds=_seconds(response.eval_duration),
        )


def _seconds(duration_ns: int | None) -> float | None:
    return None if duration_ns is None else duration_ns / NANOSECONDS_PER_SECOND
