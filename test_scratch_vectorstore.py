"""Unit tests for ScratchVectorStore cosine similarity, MMR, and persistence."""

from pathlib import Path

from langchain_core.documents import Document

from rag_from_scratch.embeddings.factory import ScratchTextEmbeddings
from rag_from_scratch.vectorstore.scratch_index import ScratchVectorStore


def test_scratch_vectorstore_ranks_relevant_document_first(tmp_path: Path) -> None:
    embeddings = ScratchTextEmbeddings(dim=256)
    docs = [
        Document(
            page_content="FAISS enables fast dense vector similarity search for RAG pipelines.",
            metadata={"source": "rag.md", "chunk_id": "c1"},
        ),
        Document(
            page_content="Sourdough bread requires flour, water, salt, and fermentation.",
            metadata={"source": "baking.md", "chunk_id": "c2"},
        ),
        Document(
            page_content="ChromaDB stores vector embeddings and document metadata persistently.",
            metadata={"source": "chroma.md", "chunk_id": "c3"},
        ),
    ]

    store = ScratchVectorStore.from_documents(docs, embeddings)
    results = store.similarity_search_with_score("How does FAISS vector search work?", k=2)
    assert len(results) == 2
    assert results[0][0].metadata["chunk_id"] == "c1"
    assert results[0][1] > results[1][1]

    # Verify save/load round-trip
    save_dir = tmp_path / "scratch_index"
    store.save_local(save_dir)
    reloaded = ScratchVectorStore.load_local(save_dir, embeddings)
    assert reloaded.size == 3
    reloaded_results = reloaded.similarity_search_with_score("ChromaDB metadata", k=1)
    assert reloaded_results[0][0].metadata["chunk_id"] == "c3"

    # Verify MMR search returns requested number of unique chunks
    mmr_results = reloaded.max_marginal_relevance_search_with_score(
        "vector database embeddings", k=2, fetch_k=3
    )
    assert len(mmr_results) == 2
    assert mmr_results[0][0].metadata["chunk_id"] != mmr_results[1][0].metadata["chunk_id"]
