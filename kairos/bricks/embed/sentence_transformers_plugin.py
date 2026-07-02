from sentence_transformers import SentenceTransformer
from .base import BaseEmbed
from . import embed_registry

_MODEL_CACHE = {}  # shared across instances -> load each embedding model once per process


@embed_registry.register("sentence_transformers")
class STEmbed(BaseEmbed):
    def __init__(self, model="all-MiniLM-L6-v2", **_):
        if model not in _MODEL_CACHE:
            _MODEL_CACHE[model] = SentenceTransformer(model)
        self.model = _MODEL_CACHE[model]

    def embed(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()
