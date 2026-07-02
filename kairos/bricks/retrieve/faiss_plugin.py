import numpy as np
import faiss
from .base import BaseRetriever
from . import retrieve_registry


@retrieve_registry.register("faiss")
class FaissRetriever(BaseRetriever):
    """In-memory local alternative to pgvector. No persistence unless you add save/load."""

    def __init__(self, dim=384, top_k=4, **_):
        self.index = faiss.IndexFlatIP(dim)
        self.top_k = top_k
        self.chunks, self.sources, self.metadatas = [], [], []

    def add(self, chunks, embeddings, source="default", metadatas=None):
        metadatas = metadatas or [{} for _ in chunks]
        vecs = np.array(embeddings, dtype="float32")
        self.index.add(vecs)
        self.chunks += chunks
        self.sources += [source] * len(chunks)
        self.metadatas += metadatas
        return len(chunks)

    def search(self, query_vector, top_k=None, source=None):
        k = top_k or self.top_k
        q = np.array([query_vector], dtype="float32")
        scores, idxs = self.index.search(q, k)
        out = []
        for score, i in zip(scores[0], idxs[0]):
            if i == -1:
                continue
            if source and self.sources[i] != source:
                continue
            out.append({"content": self.chunks[i], "source": self.sources[i],
                        "metadata": self.metadatas[i], "score": float(score)})
        return out
