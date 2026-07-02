from .base import BaseIntent
from . import intent_registry


@intent_registry.register("keyword")
class KeywordIntent(BaseIntent):
    def __init__(self, topics=None, fallback="general", keywords=None, **_):
        self.topics = topics or []
        self.fallback = fallback
        self.keywords = keywords or {t: [t] for t in self.topics}

    def classify(self, message):
        low = message.lower()
        for topic, kws in self.keywords.items():
            if any(kw.lower() in low for kw in kws):
                return {"topic": topic, "confidence": 0.9}
        return {"topic": self.fallback, "confidence": 0.3}
