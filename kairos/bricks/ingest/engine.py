import os
import re
from pypdf import PdfReader


class IngestEngine:
    """Offline: load documents, chunk them, embed, write to the retrieval store."""

    def __init__(self, embed_brick, retrieve_brick, chunk_size=500, chunk_overlap=50, **_):
        self.embed = embed_brick
        self.retrieve = retrieve_brick
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _read(self, path):
        if path.lower().endswith(".pdf"):
            reader = PdfReader(path)
            return "\n".join(p.extract_text() or "" for p in reader.pages)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _chunk(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start:start + self.chunk_size])
            start += self.chunk_size - self.chunk_overlap
        return [c for c in chunks if c.strip()]

    def run(self, paths, source=None):
        total = 0
        for path in paths:
            text = self._read(path)
            chunks = self._chunk(text)
            if not chunks:
                continue
            embeddings = self.embed.embed(chunks)
            src = source or os.path.basename(path)
            total += self.retrieve.add(chunks, embeddings, source=src)
        return {"n_chunks_indexed": total}
