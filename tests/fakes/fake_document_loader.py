from pathlib import Path

from enterprise_gpt.domain.document import Document


class FakeDocumentLoader:
    def __init__(self, documents: dict[Path, list[Document]]) -> None:
        self.documents = documents

    def load(self, path: Path) -> list[Document]:
        return self.documents[path]
