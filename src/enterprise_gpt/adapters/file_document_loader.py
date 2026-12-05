from pathlib import Path

from pypdf import PdfReader

from enterprise_gpt.domain.document import Document


class FileDocumentLoader:
    """PDF читает по страницам, Markdown и TXT — целиком."""

    def load(self, path: Path) -> list[Document]:
        match path.suffix.lower():
            case ".pdf":
                with path.open("rb") as stream:
                    reader = PdfReader(stream)
                    return [
                        Document(text=page.extract_text(), source=path.name, page=number)
                        for number, page in enumerate(reader.pages, start=1)
                    ]
            case ".md" | ".txt":
                return [Document(text=path.read_text(encoding="utf-8-sig"), source=path.name)]
            case _:
                raise ValueError(f"Неподдерживаемый формат документа: {path.name}")
