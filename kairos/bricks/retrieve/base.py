class BaseRetriever:
    def add(self, chunks: list, embeddings: list, source: str = "default", metadatas=None) -> int:
        raise NotImplementedError

    def search(self, query_vector, top_k: int = 4, source: str = None) -> list:
        """-> list[{content, source, metadata, score}]"""
        raise NotImplementedError

    def list_sources(self) -> list:
        raise NotImplementedError
