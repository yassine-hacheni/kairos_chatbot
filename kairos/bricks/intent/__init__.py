from kairos.registry import Registry
intent_registry = Registry("kairos-intent")

from . import keyword_plugin, embedding_plugin, llm_plugin  # noqa: F401
