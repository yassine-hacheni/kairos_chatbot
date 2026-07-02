from kairos.registry import Registry
embed_registry = Registry("kairos-embed")

from . import sentence_transformers_plugin, openai  # noqa: F401
