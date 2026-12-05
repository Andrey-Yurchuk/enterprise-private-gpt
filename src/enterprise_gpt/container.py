"""Сборка сценария ответа с конкретными адаптерами"""

from ollama import Client

from enterprise_gpt.adapters.embedding_model import build_embedder
from enterprise_gpt.adapters.ollama_llm import OllamaLLM
from enterprise_gpt.application.answer_question import AnswerQuestion
from enterprise_gpt.application.ports.vector_store import VectorStore
from enterprise_gpt.config import Settings


def build_answer_question(
    settings: Settings, store: VectorStore, *, local_files_only: bool = False
) -> AnswerQuestion:
    client = Client(host=settings.ollama_host, timeout=600)
    embedder = build_embedder(local_files_only=local_files_only)
    return AnswerQuestion(embedder, store, OllamaLLM(client, settings.ollama_model))
