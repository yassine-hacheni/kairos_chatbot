from .base import BaseRetriever
from . import retrieve_registry


@retrieve_registry.register("chroma")
class ChromaRetriever(BaseRetriever):
    """Stub — install chromadb and implement if this backend is needed."""

    def __init__(self, **_):
        raise NotImplementedError("kairos-retrieve: 'chroma' plugin not implemented. Use 'pgvector' or 'faiss'.")
