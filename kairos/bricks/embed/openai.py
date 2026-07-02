from .base import BaseEmbed
from . import embed_registry


@embed_registry.register("openai")
class OpenAIEmbed(BaseEmbed):
    def __init__(self, **_):
        pass

    def embed(self, texts):
        raise PermissionError("kairos-embed: 'openai' plugin is a PAID provider and is DISABLED in this deployment.")
