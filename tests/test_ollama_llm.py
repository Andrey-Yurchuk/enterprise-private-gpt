from unittest.mock import Mock

import pytest
from ollama import ChatResponse, Client, Message

from enterprise_gpt.adapters.ollama_llm import OllamaLLM
from enterprise_gpt.domain.generation import Generation


def test_ollama_sends_context_and_question_and_converts_timings() -> None:
    client = Mock(spec=Client)
    client.chat.return_value = ChatResponse(
        message=Message(role="assistant", content="  31 календарный день.  "),
        prompt_eval_duration=2_500_000_000,
        eval_duration=750_000_000,
    )

    generation = OllamaLLM(client, "qwen3.5:4b").generate(
        system="Фрагмент регламента", user="Сколько дней отпуска?"
    )

    client.chat.assert_called_once_with(
        model="qwen3.5:4b",
        messages=[
            {"role": "system", "content": "Фрагмент регламента"},
            {"role": "user", "content": "Сколько дней отпуска?"},
        ],
        stream=False,
        think=False,
        options={"num_ctx": 8192, "num_predict": 400, "temperature": 0.1},
    )
    assert generation == Generation("31 календарный день.", 2.5, 0.75)


def test_ollama_preserves_zero_seconds_and_missing_metrics() -> None:
    client = Mock(spec=Client)
    client.chat.return_value = ChatResponse(
        message=Message(role="assistant", content="Ответ"),
        prompt_eval_duration=0,
    )

    generation = OllamaLLM(client, "qwen3.5:4b").generate(system="Контекст", user="Вопрос")

    assert generation == Generation("Ответ", 0.0, None)


def test_ollama_reports_empty_answer() -> None:
    client = Mock(spec=Client)
    client.chat.return_value = ChatResponse(message=Message(role="assistant", content=" "))

    with pytest.raises(ValueError, match="пустой ответ"):
        OllamaLLM(client, "qwen3.5:4b").generate(system="Контекст", user="Вопрос")


def test_ollama_stream_keeps_partial_text_and_final_timings() -> None:
    client = Mock(spec=Client)
    client.chat.return_value = iter(
        [
            ChatResponse(message=Message(role="assistant", content="31"), done=False),
            ChatResponse(message=Message(role="assistant", content=" день"), done=False),
            ChatResponse(
                message=Message(role="assistant", content="."),
                done=True,
                prompt_eval_duration=2_000_000_000,
                eval_duration=500_000_000,
            ),
        ]
    )

    parts = list(OllamaLLM(client, "qwen3.5:4b").stream(system="Контекст", user="Вопрос"))

    assert parts == [Generation("31"), Generation("31 день"), Generation("31 день.", 2.0, 0.5)]
    assert client.chat.call_args.kwargs["stream"] is True


def test_ollama_stream_reports_truncated_response() -> None:
    client = Mock(spec=Client)
    client.chat.return_value = iter(
        [ChatResponse(message=Message(role="assistant", content="31"), done=False)]
    )

    parts = OllamaLLM(client, "qwen3.5:4b").stream(system="Контекст", user="Вопрос")

    assert next(parts).text == "31"
    with pytest.raises(ValueError, match="до окончания ответа"):
        next(parts)
