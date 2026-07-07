import os
import json
from urllib.parse import urlparse
import pymysql
from .base import BaseRetriever
from . import retrieve_registry


@retrieve_registry.register("tidb")
class TiDBRetriever(BaseRetriever):
    """TiDB Serverless/self-hosted with native VECTOR column + VEC_COSINE_DISTANCE."""

    def __init__(self, dsn_env="TIDB_DATABASE_URL", top_k=4, table="kairos_chunks", dim=1024, **_):
        dsn = os.getenv(dsn_env)
        if not dsn:
            raise EnvironmentError(f"Missing {dsn_env} env var (mysql://user:pass@host:4000/dbname).")
        u = urlparse(dsn)
        self._conn_kwargs = dict(host=u.hostname, port=u.port or 4000, user=u.username,
                                  password=u.password, database=u.path.lstrip("/"), ssl={"ssl": {}})
        self.top_k, self.table, self.dim = top_k, table, dim
        self._ensure_schema()

    def _conn(self):
        return pymysql.connect(**self._conn_kwargs, autocommit=True)

    def _ensure_schema(self):
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
                id BIGINT AUTO_RANDOM PRIMARY KEY,
                source VARCHAR(512), content TEXT,
                embedding VECTOR({self.dim}), metadata JSON);""")

    def add(self, chunks, embeddings, source="default", metadatas=None):
        metadatas = metadatas or [{} for _ in chunks]
        with self._conn() as conn, conn.cursor() as cur:
            for c, e, m in zip(chunks, embeddings, metadatas):
                cur.execute(f"INSERT INTO {self.table} (source, content, embedding, metadata) VALUES (%s,%s,%s,%s)",
                            (source, c, str(list(e)), json.dumps(m)))
        return len(chunks)

    def search(self, query_vector, top_k=None, source=None):
        k, vec_str = top_k or self.top_k, str(list(query_vector))
        with self._conn() as conn, conn.cursor() as cur:
            if source:
                cur.execute(f"""SELECT content, source, metadata, VEC_COSINE_DISTANCE(embedding, %s) AS dist
                                 FROM {self.table} WHERE source=%s ORDER BY dist LIMIT %s""", (vec_str, source, k))
            else:
                cur.execute(f"""SELECT content, source, metadata, VEC_COSINE_DISTANCE(embedding, %s) AS dist
                                 FROM {self.table} ORDER BY dist LIMIT %s""", (vec_str, k))
            rows = cur.fetchall()
        return [{"content": c, "source": s, "metadata": json.loads(m) if m else {}, "score": 1 - float(d)}
                for c, s, m, d in rows]

    def list_sources(self):
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT DISTINCT source FROM {self.table} ORDER BY source;")
            return [r[0] for r in cur.fetchall()]
