from sentence_transformers import CrossEncoder
from .base import BaseReranker
from . import rerank_registry

_MODEL_CACHE = {}  # shared across instances -> load each cross-encoder once per process


@rerank_registry.register("cross_encoder")
class CrossEncoderReranker(BaseReranker):
    def __init__(self, model="cross-encoder/ms-marco-MiniLM-L-6-v2", **_):
        if model not in _MODEL_CACHE:
            _MODEL_CACHE[model] = CrossEncoder(model)
        self.model = _MODEL_CACHE[model]

    def rerank(self, query, chunks, top_k):
        if not chunks:
            return chunks
        pairs = [(query, self._text(c)) for c in chunks]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        out = []
        for c, score in ranked[:top_k]:
            c = dict(c)
            c["rerank_score"] = float(score)
            out.append(c)
        return out

    @staticmethod
    def _text(chunk):
        meta = chunk.get("metadata") or {}
        if meta.get("type") == "table":
            return meta.get("table_markdown", chunk.get("content", ""))
        return chunk.get("content", "")
