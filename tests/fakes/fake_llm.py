from collections.abc import Iterator

from enterprise_gpt.domain.generation import Generation


class FakeLLM:
    def __init__(self, generation: Generation) -> None:
        self.generation = generation
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, system: str, user: str) -> Generation:
        self.calls.append((system, user))
        return self.generation

    def stream(self, *, system: str, user: str) -> Iterator[Generation]:
        yield self.generate(system=system, user=user)
