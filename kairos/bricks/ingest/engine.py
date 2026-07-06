import os
import re
import pdfplumber
from pypdf import PdfReader


class IngestEngine:
    """Offline: load documents, chunk narrative text, extract & summarize tables, embed, write to the store.

    Tables are extracted separately from prose. Each table is converted to markdown,
    summarized by the LLM (columns + notable content), and the *summary* is embedded —
    but the full markdown table is kept in metadata so it can be reinjected whole at
    retrieval time (see ChatEngine), instead of only surfacing a lossy text fragment.
    """

    def __init__(self, embed_brick, retrieve_brick, llm_brick=None, chunk_size=500, chunk_overlap=50, **_):
        self.embed = embed_brick
        self.retrieve = retrieve_brick
        self.llm = llm_brick
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _read_text(self, path):
        if path.lower().endswith(".pdf"):
            reader = PdfReader(path)
            return "\n".join(p.extract_text() or "" for p in reader.pages)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _extract_tables(self, path):
        """PDF only -> list of {markdown, n_rows, n_cols, page}."""
        if not path.lower().endswith(".pdf"):
            return []
        tables = []
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                for raw_table in page.extract_tables():
                    if not raw_table or len(raw_table) < 2:
                        continue  # need at least a header + one data row
                    md = self._table_to_markdown(raw_table)
                    tables.append({"markdown": md, "n_rows": len(raw_table), "n_cols": len(raw_table[0]), "page": page_num})
        return tables

    def _table_to_markdown(self, rows):
        clean = [[("" if c is None else str(c).strip()) for c in row] for row in rows]
        header, body = clean[0], clean[1:]
        lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
        for row in body:
            row = (row + [""] * len(header))[:len(header)]  # pad/truncate to header width
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def _summarize_table(self, markdown):
        if self.llm is None:
            header_line = markdown.split("\n")[0].strip("| ").replace("|", ", ")
            return f"Table with columns: {header_line}"
        prompt = (
            "Summarize what this table contains in 2-3 sentences: its columns, the kind of data "
            "in it, and any notable values. This summary is used for semantic search, so be "
            "specific about terms someone might search for.\n\n" + markdown
        )
        result = self.llm.chat([{"role": "user", "content": prompt}])
        return result["text"].strip()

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
            src = source or os.path.basename(path)

            # 1. narrative text -> normal overlapping chunks
            chunks = self._chunk(self._read_text(path))
            if chunks:
                embeddings = self.embed.embed(chunks)
                metadatas = [{"type": "text"} for _ in chunks]
                total += self.retrieve.add(chunks, embeddings, source=src, metadatas=metadatas)

            # 2. tables -> one summarized chunk per table, full table kept in metadata
            tables = self._extract_tables(path)
            if tables:
                summaries = [self._summarize_table(t["markdown"]) for t in tables]
                embeddings = self.embed.embed(summaries)
                metadatas = [{"type": "table", "table_markdown": t["markdown"], "page": t["page"]} for t in tables]
                total += self.retrieve.add(summaries, embeddings, source=src, metadatas=metadatas)

        return {"n_chunks_indexed": total}
