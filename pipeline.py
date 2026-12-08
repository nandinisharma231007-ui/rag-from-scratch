"""High-level RAGPipeline orchestrating indexing, retrieval, and grounded Q&A."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from rag_from_scratch.config import RAGConfig, get_config
from rag_from_scratch.embeddings.factory import create_embeddings
from rag_from_scratch.ingestion.chunker import chunk_documents
from rag_from_scratch.ingestion.loaders import load_documents
from rag_from_scratch.retrieval.chain import GroundedRAGChain, RAGResponse
from rag_from_scratch.retrieval.retriever import RetrievedChunk, SemanticRetriever
from rag_from_scratch.vectorstore.store import VectorStoreManager


@dataclass(frozen=True)
class IngestionStats:
    """Summary metrics produced after indexing documents."""

    documents_loaded: int
    chunks_created: int
    backend: str
    persist_dir: str


class RAGPipeline:
    """Production-ready orchestrator for document indexing and grounded RAG queries."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()
        self.embeddings = create_embeddings(self.config)
        self.store_manager = VectorStoreManager(self.config, self.embeddings)
        self.retriever = SemanticRetriever(self.store_manager, self.config)
        self.chain = GroundedRAGChain(self.retriever, self.config)

    def ingest_paths(
        self,
        paths: str | Path | Iterable[str | Path],
        incremental: bool = False,
    ) -> IngestionStats:
        """Load, chunk, embed, and index documents from files or directories."""
        docs = load_documents(paths)
        if not docs:
            raise ValueError("No supported documents were found to index.")
        return self.ingest_documents(docs, incremental=incremental)

    def ingest_documents(
        self,
        documents: list[Document],
        incremental: bool = False,
    ) -> IngestionStats:
        """Chunk and index pre-loaded LangChain `Document` objects."""
        chunks = chunk_documents(
            documents=documents,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            mode=self.config.chunker_mode,
        )
        if incremental:
            count = self.store_manager.add_documents(chunks)
        else:
            count = self.store_manager.build_and_persist(chunks)

        return IngestionStats(
            documents_loaded=len(documents),
            chunks_created=count,
            backend=self.store_manager.backend,
            persist_dir=str(self.store_manager.persist_dir),
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Run semantic search without LLM generation."""
        return self.retriever.retrieve(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    def query(
        self,
        question: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> RAGResponse:
        """Execute full Retrieval-Augmented Generation with citations."""
        return self.chain.invoke(
            question=question,
            top_k=top_k,
            score_threshold=score_threshold,
        )
