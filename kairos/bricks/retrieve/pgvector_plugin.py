import os
import json
import psycopg2
from psycopg2.extras import execute_values, RealDictCursor
from .base import BaseRetriever
from . import retrieve_registry


@retrieve_registry.register("pgvector")
class PgVectorRetriever(BaseRetriever):
    def __init__(self, dsn_env="DATABASE_URL", top_k=4, table="kairos_chunks", dim=384, **_):
        self.dsn = os.getenv(dsn_env)
        if not self.dsn:
            raise EnvironmentError(f"Missing {dsn_env} env var (postgres connection string).")
        self.top_k = top_k
        self.table = table
        self.dim = dim
        self._ensure_schema()

    def _conn(self):
        return psycopg2.connect(self.dsn)

    def _ensure_schema(self):
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
                id SERIAL PRIMARY KEY, source TEXT, content TEXT,
                embedding VECTOR({self.dim}), metadata JSONB);""")
            conn.commit()

    def add(self, chunks, embeddings, source="default", metadatas=None):
        metadatas = metadatas or [{} for _ in chunks]
        rows = [(source, c, e, json.dumps(m)) for c, e, m in zip(chunks, embeddings, metadatas)]
        with self._conn() as conn, conn.cursor() as cur:
            execute_values(cur, f"INSERT INTO {self.table} (source, content, embedding, metadata) VALUES %s",
                            rows, template="(%s,%s,%s,%s)")
            conn.commit()
        return len(rows)

    def search(self, query_vector, top_k=None, source=None):
        k = top_k or self.top_k
        with self._conn() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            if source:
                cur.execute(f"""SELECT content, source, metadata, 1 - (embedding <=> %s::vector) AS score
                                 FROM {self.table} WHERE source=%s
                                 ORDER BY embedding <=> %s::vector LIMIT %s""",
                            (query_vector, source, query_vector, k))
            else:
                cur.execute(f"""SELECT content, source, metadata, 1 - (embedding <=> %s::vector) AS score
                                 FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s""",
                            (query_vector, query_vector, k))
            return cur.fetchall()

    def list_sources(self):
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT DISTINCT source FROM {self.table} ORDER BY source;")
            return [r[0] for r in cur.fetchall()]
