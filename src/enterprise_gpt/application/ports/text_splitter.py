from typing import Protocol

from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.document import Document


class TextSplitter(Protocol):
    def split(self, document: Document) -> list[Chunk]: ...
