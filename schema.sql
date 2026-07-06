-- NOTE: the embedding column's dimension MUST match kairos-embed's model output size,
-- and MUST match kairos-retrieve.params.dim in config.yaml.
--   all-MiniLM-L6-v2 -> 384   |   BAAI/bge-m3 -> 1024
-- If you switch embedding models on an existing deployment, the old vectors are NOT
-- compatible with the new dimension — drop and re-ingest (see bottom of this file).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kairos_chunks (
    id SERIAL PRIMARY KEY,
    source TEXT,
    content TEXT,
    embedding VECTOR(1024),
    metadata JSONB
);
CREATE INDEX IF NOT EXISTS kairos_chunks_embedding_idx
    ON kairos_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE TABLE IF NOT EXISTS kairos_messages (
    id SERIAL PRIMARY KEY,
    conversation_id TEXT,
    role TEXT,
    content TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS kairos_messages_conv_idx ON kairos_messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS kairos_summary (
    conversation_id TEXT PRIMARY KEY,
    summary TEXT,
    updated_at TIMESTAMPTZ DEFAULT now()
);

-- To switch embedding models on an existing deployment (dimension change),
-- drop the table and re-ingest everything with the new model:
--   DROP TABLE IF EXISTS kairos_chunks;
-- then rerun ingestion (python ingest_cli.py ...) — app.py/pgvector_plugin will
-- recreate the table with the dimension set in config.yaml automatically.

