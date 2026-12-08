"""FastAPI REST API for document ingestion and grounded RAG queries."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.pipeline import RAGPipeline
from rag_from_scratch.retrieval.chain import RAGResponse


class IngestRequest(BaseModel):
    path: str = Field(..., description="File or directory path containing documents.")
    incremental: bool = Field(
        default=False,
        description="Append to existing index instead of rebuilding.",
    )


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_created: int
    backend: str
    persist_dir: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline(config=RAGConfig())


def create_app() -> FastAPI:
    application = FastAPI(
        title="RAG From Scratch API",
        version="0.1.0",
        description="Semantic search and grounded Retrieval-Augmented Generation API.",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        cfg = get_pipeline().config
        return {
            "status": "ok",
            "vectorstore_backend": cfg.vectorstore_backend,
            "embedding_provider": cfg.embedding_provider,
            "llm_provider": cfg.llm_provider,
        }

    @application.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest) -> IngestResponse:
        target = Path(payload.path)
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"Path not found: {payload.path}")
        try:
            stats = get_pipeline().ingest_paths(target, incremental=payload.incremental)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(
            documents_loaded=stats.documents_loaded,
            chunks_created=stats.chunks_created,
            backend=stats.backend,
            persist_dir=stats.persist_dir,
        )

    @application.post("/query", response_model=RAGResponse)
    def query(payload: QueryRequest) -> RAGResponse:
        try:
            return get_pipeline().query(
                question=payload.question,
                top_k=payload.top_k,
                score_threshold=payload.score_threshold,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=400,
                detail="Vector store not initialized. Call POST /ingest first.",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return application


app = create_app()
