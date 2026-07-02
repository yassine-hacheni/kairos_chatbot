from kairos.registry import Registry
llm_registry = Registry("kairos-llm")

from . import local, anthropic, openai  # noqa: F401  (triggers @register)
