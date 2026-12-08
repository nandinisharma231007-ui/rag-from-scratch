"""Unit tests for the from-scratch recursive text chunker."""

from langchain_core.documents import Document
import pytest

from rag_from_scratch.ingestion.chunker import ScratchRecursiveChunker, chunk_documents


def test_chunker_validates_parameters() -> None:
    with pytest.raises(ValueError):
        ScratchRecursiveChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        ScratchRecursiveChunker(chunk_size=100, chunk_overlap=100)


def test_chunker_handles_empty_and_short_text() -> None:
    chunker = ScratchRecursiveChunker(chunk_size=200, chunk_overlap=40)
    assert chunker.split_text("   ") == []
    assert chunker.split_text("Short text.") == ["Short text."]


def test_chunker_splits_long_text_with_overlap_and_metadata() -> None:
    paragraphs = [
        "Paragraph one explains semantic search and dense vector embeddings in detail.",
        "Paragraph two describes how FAISS and ChromaDB index chunks for fast lookup.",
        "Paragraph three focuses on grounded prompts and inline citations to reduce hallucinations.",
    ]
    doc = Document(
        page_content="\n\n".join(paragraphs),
        metadata={"source": "guide.md", "doc_id": "abc123"},
    )

    chunks = chunk_documents([doc], chunk_size=120, chunk_overlap=25, mode="scratch")
    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 120
        assert chunk.metadata["source"] == "guide.md"
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_id"] == f"abc123::chunk_{idx}"
