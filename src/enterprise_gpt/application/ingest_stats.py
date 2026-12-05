from dataclasses import dataclass


@dataclass(frozen=True)
class IngestStats:
    files: int
    pages: int  # Страницы PDF, которые загрузчик передал на нарезку
    chunks: int
    elapsed_seconds: float
