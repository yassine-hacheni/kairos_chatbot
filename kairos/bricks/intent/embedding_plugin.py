import numpy as np
from .base import BaseIntent
from . import intent_registry


@intent_registry.register("embedding")
class EmbeddingIntent(BaseIntent):
    """Requires embed_brick injected at construction time (see app.py wiring)."""

    def __init__(self, embed_brick, topics=None, fallback="general", **_):
        self.embed = embed_brick
        self.fallback = fallback
        topics = topics or []
        self.topic_vecs = {t: np.array(embed_brick.embed([t])[0]) for t in topics}

    def classify(self, message):
        if not self.topic_vecs:
            return {"topic": self.fallback, "confidence": 0.0}
        v = np.array(self.embed.embed([message])[0])
        best_topic, best_score = self.fallback, -1.0
        for t, tv in self.topic_vecs.items():
            score = float(np.dot(v, tv) / (np.linalg.norm(v) * np.linalg.norm(tv) + 1e-8))
            if score > best_score:
                best_topic, best_score = t, score
        return {"topic": best_topic, "confidence": max(0.0, best_score)}
