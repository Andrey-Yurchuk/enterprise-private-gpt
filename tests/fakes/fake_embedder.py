class FakeEmbedder:
    def __init__(self) -> None:
        self.document_batches: list[list[str]] = []
        self.questions: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(texts)
        return [[float(len(text))] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.questions.append(text)
        return [1.0]
