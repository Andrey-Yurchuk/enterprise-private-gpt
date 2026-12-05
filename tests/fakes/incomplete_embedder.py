from tests.fakes.fake_embedder import FakeEmbedder


class IncompleteEmbedder(FakeEmbedder):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = super().embed_documents(texts)
        return vectors if len(self.document_batches) == 1 else []
