from .base import BaseIntent
from . import intent_registry


@intent_registry.register("llm")
class LLMIntent(BaseIntent):
    """Requires llm_brick injected at construction time (see app.py wiring)."""

    def __init__(self, llm_brick, topics=None, fallback="general", **_):
        self.llm = llm_brick
        self.topics = topics or []
        self.fallback = fallback

    def classify(self, message):
        topics_str = ", ".join(self.topics) or "general"
        prompt = (f'Classify this message into exactly one topic from [{topics_str}]. '
                   f'Reply with only the topic word, nothing else.\nMessage: "{message}"')
        result = self.llm.chat([{"role": "user", "content": prompt}])
        topic = result["text"].strip().lower().strip(".")
        if topic not in [t.lower() for t in self.topics]:
            topic = self.fallback
        return {"topic": topic, "confidence": 0.7}
