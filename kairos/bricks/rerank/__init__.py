from kairos.registry import Registry
rerank_registry = Registry("kairos-rerank")

from . import cross_encoder_plugin  # noqa: F401  (triggers @register)
