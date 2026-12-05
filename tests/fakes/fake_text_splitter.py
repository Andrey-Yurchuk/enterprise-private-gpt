from enterprise_gpt.domain.chunk import Chunk
from enterprise_gpt.domain.document import Document


class FakeTextSplitter:
    def split(self, document: Document) -> list[Chunk]:
        chunk_id = f"{document.source}:{document.page}:0"
        return [Chunk(chunk_id, document.text, document.source, document.page, 0)]
