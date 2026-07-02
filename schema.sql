CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kairos_chunks (
    id SERIAL PRIMARY KEY,
    source TEXT,
    content TEXT,
    embedding VECTOR(384),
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
