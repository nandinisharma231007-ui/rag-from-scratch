"""End-to-end tests for ingestion, retrieval, grounded Q&A, and hallucination gating."""

from pathlib import Path

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.evaluation.metrics import evaluate_pipeline
from rag_from_scratch.pipeline import RAGPipeline


def test_end_to_end_rag_pipeline_and_hallucination_guard(tmp_path: Path) -> None:
    sample_docs = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
    config = RAGConfig(
        vectorstore_backend="scratch",
        vectorstore_dir=tmp_path / "vs",
        embedding_provider="scratch",
        llm_provider="extractive",
        chunker_mode="scratch",
        chunk_size=450,
        chunk_overlap=80,
        top_k=3,
        similarity_threshold=0.20,
    )

    pipeline = RAGPipeline(config=config)
    stats = pipeline.ingest_paths(sample_docs)
    assert stats.documents_loaded == 3
    assert stats.chunks_created >= 3

    # In-domain query should return a grounded answer with citations
    grounded_resp = pipeline.query("How does RAG reduce hallucinations?")
    assert grounded_resp.grounded is True
    assert len(grounded_resp.citations) >= 1
    assert "hallucination" in grounded_resp.answer.lower() or "context" in grounded_resp.answer.lower()

    # Out-of-domain query should trigger abstention to prevent hallucination
    ood_resp = pipeline.query("Who won the 1998 FIFA World Cup final?")
    assert ood_resp.grounded is False
    assert ood_resp.citations == []

    # Evaluation suite should pass all default cases
    report = evaluate_pipeline(pipeline)
    assert report.passed == report.total_cases
    assert report.refusal_accuracy == 1.0
