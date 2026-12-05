from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    text: str
    source: str
    page: int | None = None  # Для PDF нумерация с единицы
