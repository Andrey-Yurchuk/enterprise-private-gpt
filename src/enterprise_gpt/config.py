from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Читает параметры сервисов из окружения и локального .env"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    qdrant_url: str = "http://127.0.0.1:6333"
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"
