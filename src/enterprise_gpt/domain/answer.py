from dataclasses import dataclass

from enterprise_gpt.domain.answer_timings import AnswerTimings
from enterprise_gpt.domain.retrieved_chunk import RetrievedChunk


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[RetrievedChunk, ...]
    timings: AnswerTimings
