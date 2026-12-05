from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerTimings:
    embedding_seconds: float
    search_seconds: float
    llm_seconds: float
    prefill_seconds: float | None = None
    decode_seconds: float | None = None
