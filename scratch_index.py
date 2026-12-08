"""From-scratch dense vector index using cosine similarity and MMR."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return matrix / safe_norms


class ScratchVectorStore:
    """Pure NumPy dense vector index supporting cosine similarity, MMR, and persistence."""

    def __init__(self, embeddings: Embeddings) -> None:
        self.embeddings = embeddings
        self._documents: list[Document] = []
        self._vectors: np.ndarray | None = None

    @property
    def size(self) -> int:
        return len(self._documents)

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Embed and append documents to the in-memory index."""
        if not documents:
            return []

        texts = [doc.page_content for doc in documents]
        raw_vectors = np.asarray(self.embeddings.embed_documents(texts), dtype=np.float32)
        normalized = _normalize_rows(raw_vectors)

        if self._vectors is None:
            self._vectors = normalized
        else:
            self._vectors = np.vstack([self._vectors, normalized])

        ids: list[str] = []
        for idx, doc in enumerate(documents):
            chunk_id = str(doc.metadata.get("chunk_id") or f"doc_{self.size + idx}")
            ids.append(chunk_id)
            self._documents.append(doc)
        return ids

    @classmethod
    def from_documents(
        cls, documents: list[Document], embeddings: Embeddings
    ) -> ScratchVectorStore:
        """Create and populate a `ScratchVectorStore` from documents."""
        store = cls(embeddings=embeddings)
        store.add_documents(documents)
        return store

    def _score_query(self, query: str) -> np.ndarray:
        if self._vectors is None or self.size == 0:
            return np.array([], dtype=np.float32)

        q_vec = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm <= 1e-12:
            return np.zeros(self.size, dtype=np.float32)
        q_vec = q_vec / q_norm
        # Cosine similarity clamped to [0, 1] for consistent relevance gating
        sims = self._vectors @ q_vec
        return np.clip(sims, 0.0, 1.0)

    def similarity_search_with_score(
        self, query: str, k: int = 4
    ) -> list[tuple[Document, float]]:
        """Return the top-k documents and their cosine similarity scores."""
        if self.size == 0 or k <= 0:
            return []

        scores = self._score_query(query)
        top_k = min(k, self.size)
        ranked_indices = np.argsort(-scores)[:top_k]
        return [(self._documents[int(i)], float(scores[int(i)])) for i in ranked_indices]

    def max_marginal_relevance_search_with_score(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 16,
        lambda_mult: float = 0.65,
    ) -> list[tuple[Document, float]]:
        """Select top-k diverse, relevant chunks using Maximal Marginal Relevance (MMR)."""
        if self.size == 0 or k <= 0 or self._vectors is None:
            return []

        scores = self._score_query(query)
        pool_size = min(max(fetch_k, k), self.size)
        candidate_indices = list(map(int, np.argsort(-scores)[:pool_size]))

        selected: list[int] = []
        while candidate_indices and len(selected) < min(k, self.size):
            if not selected:
                best_idx = candidate_indices[0]
            else:
                selected_vecs = self._vectors[selected]
                best_idx = candidate_indices[0]
                best_mmr = -float("inf")
                for idx in candidate_indices:
                    redundancy = float(np.max(selected_vecs @ self._vectors[idx]))
                    mmr_score = lambda_mult * float(scores[idx]) - (1.0 - lambda_mult) * redundancy
                    if mmr_score > best_mmr:
                        best_mmr = mmr_score
                        best_idx = idx

            selected.append(best_idx)
            candidate_indices.remove(best_idx)

        return [(self._documents[idx], float(scores[idx])) for idx in selected]

    def save_local(self, directory: str | Path) -> None:
        """Persist vectors and document metadata safely using `.npy` and JSON."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        vectors_to_save = (
            self._vectors if self._vectors is not None else np.empty((0, 0), dtype=np.float32)
        )
        np.save(target / "vectors.npy", vectors_to_save)

        serialized_docs = [
            {"page_content": doc.page_content, "metadata": doc.metadata}
            for doc in self._documents
        ]
        (target / "documents.json").write_text(
            json.dumps(serialized_docs, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_local(
        cls, directory: str | Path, embeddings: Embeddings
    ) -> ScratchVectorStore:
        """Load a persisted `ScratchVectorStore` from disk."""
        source = Path(directory)
        docs_path = source / "documents.json"
        vecs_path = source / "vectors.npy"
        if not docs_path.exists() or not vecs_path.exists():
            raise FileNotFoundError(f"No scratch vector store found at {source}")

        raw_docs = json.loads(docs_path.read_text(encoding="utf-8"))
        store = cls(embeddings=embeddings)
        store._documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in raw_docs
        ]
        loaded_vecs = np.load(vecs_path)
        store._vectors = loaded_vecs if loaded_vecs.size > 0 else None
        return store
