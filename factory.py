"""Embedding model factory supporting HuggingFace, OpenAI, and a scratch local baseline."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from langchain_core.embeddings import Embeddings

from rag_from_scratch.config import RAGConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


class ScratchTextEmbeddings(Embeddings):
    """Deterministic local feature-hashing embeddings implemented from scratch.

    Projects weighted word unigrams, bigrams, and character trigrams into an
    L2-normalized dense vector so cosine similarity works cleanly offline without
    downloading external weights or calling remote APIs.
    """

    def __init__(self, dim: int = 384) -> None:
        if dim < 32:
            raise ValueError("Embedding dimension must be at least 32.")
        self.dim = dim

    def _extract_features(self, text: str) -> Counter[str]:
        tokens = _TOKEN_RE.findall(text.lower())
        features: Counter[str] = Counter()

        content_tokens = [tok for tok in tokens if tok not in _STOPWORDS]
        for tok in content_tokens:
            features[f"w:{tok}"] += 2.0
            # Light stemming prefix to boost morphological overlap (e.g. halluci*)
            if len(tok) > 5:
                features[f"p:{tok[:5]}"] += 1.0
            if len(tok) >= 3:
                padded = f"<{tok}>"
                for idx in range(len(padded) - 2):
                    features[f"c:{padded[idx : idx + 3]}"] += 0.5

        for idx in range(len(content_tokens) - 1):
            bigram = f"b:{content_tokens[idx]}_{content_tokens[idx + 1]}"
            features[bigram] += 1.5

        return features

    def _embed_single(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        features = self._extract_features(text)
        if not features:
            return vec

        for feature, raw_weight in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = (1.0 + math.log(raw_weight)) * sign
            vec[bucket] += weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        return self._embed_single(text)


def create_embeddings(config: RAGConfig) -> Embeddings:
    """Instantiate the configured LangChain-compatible embedding model."""
    provider = config.embedding_provider

    if provider == "scratch":
        return ScratchTextEmbeddings(dim=config.scratch_embedding_dim)

    if provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=config.huggingface_embedding_model,
            encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=config.openai_embedding_model,
            api_key=config.openai_api_key,
        )

    raise ValueError(f"Unsupported embedding provider: {provider}")
