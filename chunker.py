"""Text chunking implementations: from-scratch recursive splitter & LangChain wrapper."""

from __future__ import annotations

from typing import Literal

from langchain_core.documents import Document


class ScratchRecursiveChunker:
    """From-scratch recursive text chunker with boundary awareness and overlap.

    Splits text hierarchically using paragraphs, newlines, sentences, and words so
    each chunk stays within `chunk_size` characters while preserving `chunk_overlap`
    characters of trailing context for continuity across chunk boundaries.
    """

    DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ", "")

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split_text(self, text: str) -> list[str]:
        """Split a raw string into overlapping chunks."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        pieces = self._split_recursive(cleaned, self.separators)
        return self._merge_with_overlap(pieces)

    def _split_recursive(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size or not separators:
            return self._hard_split(text)

        sep = separators[0]
        if sep == "":
            return self._hard_split(text)

        if sep not in text:
            return self._split_recursive(text, separators[1:])

        raw_parts = text.split(sep)
        result: list[str] = []
        for idx, part in enumerate(raw_parts):
            piece = part + sep if (idx < len(raw_parts) - 1 and sep.strip()) else part
            piece = piece.strip()
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                result.append(piece)
            else:
                result.extend(self._split_recursive(piece, separators[1:]))
        return result

    def _hard_split(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            segment = text[start:end].strip()
            if segment:
                chunks.append(segment)
            if end >= len(text):
                break
            start += step
        return chunks

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""

        for piece in pieces:
            candidate = f"{current} {piece}".strip() if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current)
                overlap_tail = current[-self.chunk_overlap :].lstrip() if self.chunk_overlap else ""
                if overlap_tail and len(overlap_tail) + 1 + len(piece) <= self.chunk_size:
                    current = f"{overlap_tail} {piece}".strip()
                else:
                    current = piece
            else:
                chunks.append(piece[: self.chunk_size])
                current = ""

        if current:
            chunks.append(current)
        return chunks

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split a list of `Document` objects while preserving and enriching metadata."""
        chunked_docs: list[Document] = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            total = len(chunks)
            for idx, chunk_text in enumerate(chunks):
                metadata = dict(doc.metadata)
                doc_id = metadata.get("doc_id", "doc")
                metadata["chunk_index"] = idx
                metadata["total_chunks"] = total
                metadata["chunk_id"] = f"{doc_id}::chunk_{idx}"
                chunked_docs.append(Document(page_content=chunk_text, metadata=metadata))
        return chunked_docs


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    mode: Literal["scratch", "langchain"] = "scratch",
) -> list[Document]:
    """Chunk documents using either the from-scratch splitter or LangChain's splitter."""
    if mode == "scratch":
        return ScratchRecursiveChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ).split_documents(documents)

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = splitter.split_documents(documents)
    for idx, doc in enumerate(split_docs):
        doc_id = doc.metadata.get("doc_id", "doc")
        doc.metadata["chunk_index"] = idx
        doc.metadata["chunk_id"] = f"{doc_id}::chunk_{idx}"
    return split_docs
