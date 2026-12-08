"""Semantic retriever with relevance thresholding and deduplication."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.vectorstore.store import VectorStoreManager


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk paired with its similarity score."""

    document: Document
    score: float

    @property
    def source(self) -> str:
        return str(self.document.metadata.get("source", "unknown"))

    @property
    def filename(self) -> str:
        return str(self.document.metadata.get("filename", self.source))

    @property
    def chunk_id(self) -> str:
        return str(self.document.metadata.get("chunk_id", "chunk_0"))


class SemanticRetriever:
    """Retrieves relevant chunks and filters low-similarity noise to curb hallucinations."""

    def __init__(self, store_manager: VectorStoreManager, config: RAGConfig) -> None:
        self.store_manager = store_manager
        self.config = config

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
        use_mmr: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Return chunks whose similarity score meets `score_threshold`."""
        k = top_k if top_k is not None else self.config.top_k
        threshold = (
            score_threshold
            if score_threshold is not None
            else self.config.similarity_threshold
        )

        raw_results = self.store_manager.search_with_scores(
            query=query,
            k=k,
            use_mmr=use_mmr,
        )

        seen_texts: set[str] = set()
        filtered: list[RetrievedChunk] = []
        for doc, score in raw_results:
            if score < threshold:
                continue
            normalized_key = " ".join(doc.page_content.split())
            if normalized_key in seen_texts:
                continue
            seen_texts.add(normalized_key)
            filtered.append(RetrievedChunk(document=doc, score=round(score, 4)))

        return filtered
