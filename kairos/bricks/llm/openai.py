from .base import BaseLLM
from . import llm_registry


@llm_registry.register("openai")
class OpenAILLM(BaseLLM):
    def __init__(self, **_):
        pass

    def chat(self, messages, **kwargs):
        raise PermissionError("kairos-llm: 'openai' plugin is a PAID provider and is DISABLED in this deployment.")
