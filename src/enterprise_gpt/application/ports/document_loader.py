from pathlib import Path
from typing import Protocol

from enterprise_gpt.domain.document import Document


class DocumentLoader(Protocol):
    def load(self, path: Path) -> list[Document]: ...
