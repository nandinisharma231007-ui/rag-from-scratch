"""Configuration management for RAG From Scratch."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RAGConfig(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Vector store settings
    vectorstore_backend: Literal["faiss", "chroma", "scratch"] = "faiss"
    vectorstore_dir: Path = Path("data/vectorstore")
    chroma_collection_name: str = "rag_documents"

    # Embedding settings
    embedding_provider: Literal["huggingface", "openai", "scratch"] = "huggingface"
    huggingface_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"
    scratch_embedding_dim: int = Field(default=384, ge=32, le=4096)

    # LLM settings
    llm_provider: Literal["openai", "ollama", "extractive"] = "openai"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Chunking settings
    chunker_mode: Literal["scratch", "langchain"] = "scratch"
    chunk_size: int = Field(default=600, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0, le=2000)

    # Retrieval & hallucination-control settings
    top_k: int = Field(default=4, ge=1, le=50)
    similarity_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    use_mmr: bool = False
    mmr_lambda: float = Field(default=0.65, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_config() -> RAGConfig:
    """Return a cached singleton configuration instance."""
    return RAGConfig()
