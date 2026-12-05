from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter

from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.document import Document


class LangChainTextSplitter:
    """Нарезает документ и сохраняет метаданные источника в каждом фрагменте."""

    def __init__(self, *, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Перекрытие должно быть неотрицательным и меньше размера фрагмента")

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator="end",
        )

    def split(self, document: Document) -> list[Chunk]:
        return [
            Chunk(
                id=str(uuid5(NAMESPACE_URL, f"{document.source}\0{document.page}\0{index}")),
                text=text,
                source=document.source,
                page=document.page,
                chunk_index=index,
            )
            for index, text in enumerate(self._splitter.split_text(document.text))
        ]
