"""Standalone end-to-end demo script (runs offline with zero API keys required)."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.evaluation.metrics import evaluate_pipeline
from rag_from_scratch.pipeline import RAGPipeline

console = Console()


def main() -> None:
    config = RAGConfig(
        vectorstore_backend="scratch",
        embedding_provider="scratch",
        llm_provider="extractive",
        similarity_threshold=0.20,
    )
    pipeline = RAGPipeline(config=config)

    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
    stats = pipeline.ingest_paths(sample_dir)
    console.print(
        Panel(
            f"Documents: {stats.documents_loaded} | Chunks: {stats.chunks_created} | "
            f"Backend: {stats.backend}",
            title="1. Indexed Knowledge Base",
            border_style="green",
        )
    )

    demo_questions = [
        "How does RAG reduce hallucinations in LLM outputs?",
        "Which vector stores are supported in this project?",
        "What is the remote work stipend and PTO policy?",
        "Who won the 1998 FIFA World Cup final?",
    ]

    for question in demo_questions:
        resp = pipeline.query(question)
        badge = "GROUNDED" if resp.grounded else "ABSTAINED (Hallucination Blocked)"
        console.print(f"\n[bold cyan]Q:[/bold cyan] {question}")
        console.print(f"[bold]Status:[/bold] {badge} ({resp.latency_ms:.1f} ms)")
        console.print(f"[bold]A:[/bold] {resp.answer}")
        if resp.citations:
            sources = ", ".join(
                f"{c.filename} ({c.score:.3f})" for c in resp.citations
            )
            console.print(f"[dim]Sources: {sources}[/dim]")

    report = evaluate_pipeline(pipeline)
    console.print(
        Panel(
            f"Passed: {report.passed}/{report.total_cases} | "
            f"Hit@K: {report.hit_at_k:.2f} | MRR: {report.mrr:.2f} | "
            f"Refusal Accuracy: {report.refusal_accuracy:.2f}",
            title="2. Evaluation Summary",
            border_style="cyan",
        )
    )


if __name__ == "__main__":
    main()
