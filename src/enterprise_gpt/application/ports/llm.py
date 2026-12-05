from typing import Protocol

from enterprise_gpt.domain.generation import Generation


class LLM(Protocol):
    def generate(self, *, system: str, user: str) -> Generation: ...
