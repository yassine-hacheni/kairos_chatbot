import os
import psycopg2
from psycopg2.extras import RealDictCursor


class Memory:
    """Short-term window (last N messages) + rolling LLM-generated summary of older turns."""

    def __init__(self, dsn_env="DATABASE_URL", window=10, llm_brick=None, **_):
        self.dsn = os.getenv(dsn_env)
        if not self.dsn:
            raise EnvironmentError(f"Missing {dsn_env} env var.")
        self.window = window
        self.llm = llm_brick
        self._ensure_schema()

    def _conn(self):
        return psycopg2.connect(self.dsn)

    def _ensure_schema(self):
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""CREATE TABLE IF NOT EXISTS kairos_messages(
                id SERIAL PRIMARY KEY, conversation_id TEXT, role TEXT, content TEXT,
                created_at TIMESTAMPTZ DEFAULT now());""")
            cur.execute("""CREATE TABLE IF NOT EXISTS kairos_summary(
                conversation_id TEXT PRIMARY KEY, summary TEXT, updated_at TIMESTAMPTZ DEFAULT now());""")
            conn.commit()

    def append(self, conversation_id, role, content):
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO kairos_messages(conversation_id, role, content) VALUES (%s,%s,%s)",
                        (conversation_id, role, content))
            conn.commit()
        self._maybe_summarize(conversation_id)

    def get_history(self, conversation_id, limit=None):
        limit = limit or self.window
        with self._conn() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""SELECT role, content FROM kairos_messages WHERE conversation_id=%s
                            ORDER BY id DESC LIMIT %s""", (conversation_id, limit))
            rows = cur.fetchall()
        return list(reversed(rows))

    def get_summary(self, conversation_id):
        with self._conn() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT summary FROM kairos_summary WHERE conversation_id=%s", (conversation_id,))
            row = cur.fetchone()
        return row["summary"] if row else ""

    def _maybe_summarize(self, conversation_id):
        if self.llm is None:
            return
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM kairos_messages WHERE conversation_id=%s", (conversation_id,))
            n = cur.fetchone()[0]
        if n <= self.window:
            return
        with self._conn() as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""SELECT role, content FROM kairos_messages WHERE conversation_id=%s
                            ORDER BY id ASC LIMIT %s""", (conversation_id, n - self.window))
            old_msgs = cur.fetchall()
        if not old_msgs:
            return
        prev_summary = self.get_summary(conversation_id)
        convo_text = "\n".join(f'{m["role"]}: {m["content"]}' for m in old_msgs)
        prompt = (f"Existing summary:\n{prev_summary}\n\nNew messages to fold in:\n{convo_text}\n\n"
                   "Write an updated, concise running summary of the conversation so far.")
        result = self.llm.chat([{"role": "user", "content": prompt}])
        new_summary = result["text"].strip()
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO kairos_summary(conversation_id, summary, updated_at) VALUES (%s,%s,now())
                           ON CONFLICT (conversation_id) DO UPDATE SET summary=EXCLUDED.summary, updated_at=now()""",
                        (conversation_id, new_summary))
            conn.commit()
