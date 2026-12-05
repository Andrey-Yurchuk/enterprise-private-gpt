from dataclasses import dataclass

from enterprise_gpt.domain.chunk import Chunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
