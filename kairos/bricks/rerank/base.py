class BaseReranker:
    def rerank(self, query: str, chunks: list, top_k: int) -> list:
        """Reorders chunks by relevance to query, returns the top_k best."""
        raise NotImplementedError
