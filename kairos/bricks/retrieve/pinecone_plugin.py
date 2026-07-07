import os
from pinecone import Pinecone, ServerlessSpec
from .base import BaseRetriever
from . import retrieve_registry


@retrieve_registry.register("pinecone")
class PineconeRetriever(BaseRetriever):
    def __init__(self, api_key_env="PINECONE_API_KEY", index_name="kairos-chunks",
                 top_k=4, dim=384, cloud="aws", region="us-east-1", **_):
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise EnvironmentError(f"Missing {api_key_env} env var (Pinecone API key).")
        self.top_k = top_k
        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self._ensure_schema(dim, cloud, region)
        self.index = self.pc.Index(index_name)

    def _ensure_schema(self, dim, cloud, region):
        if self.index_name not in [i["name"] for i in self.pc.list_indexes()]:
            self.pc.create_index(
                name=self.index_name, dimension=dim, metric="cosine",
                spec=ServerlessSpec(cloud=cloud, region=region),
            )

    def add(self, chunks, embeddings, source="default", metadatas=None):
        metadatas = metadatas or [{} for _ in chunks]
        vectors = [
            (f"{source}-{self._next_id()}", e, {"content": c, "source": source, **m})
            for c, e, m in zip(chunks, embeddings, metadatas)
        ]
        self.index.upsert(vectors=vectors)
        return len(vectors)

    def search(self, query_vector, top_k=None, source=None):
        k = top_k or self.top_k
        filter_ = {"source": {"$eq": source}} if source else None
        res = self.index.query(vector=query_vector, top_k=k, include_metadata=True, filter=filter_)
        return [
            {"content": m["metadata"].get("content"), "source": m["metadata"].get("source"),
             "metadata": {k_: v for k_, v in m["metadata"].items() if k_ not in ("content", "source")},
             "score": m["score"]}
            for m in res["matches"]
        ]

    def list_sources(self):
        # Pinecone has no native DISTINCT query; requires tracking sources separately
        # (e.g. in a small metadata store) or scanning via describe_index_stats namespaces.
        stats = self.index.describe_index_stats()
        return list(stats.get("namespaces", {}).keys())

    def _next_id(self):
        import uuid
        return uuid.uuid4().hex[:12]