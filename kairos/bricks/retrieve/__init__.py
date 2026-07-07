from kairos.registry import Registry
retrieve_registry = Registry("kairos-retrieve")

from . import pgvector_plugin, faiss_plugin, chroma_plugin, tidb_plugin  # noqa: F401
