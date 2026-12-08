"""Rich CLI entrypoint for indexing, querying, interactive chat, and evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.evaluation.metrics import evaluate_pipeline
from rag_from_scratch.pipeline import RAGPipeline

console = Console()


def _print_response(pipeline: RAGPipeline, question: str, top_k: int | None) -> None:
    response = pipeline.query(question, top_k=top_k)
    status = "[green]GROUNDED[/green]" if response.grounded else "[yellow]ABSTAINED[/yellow]"
    console.print(
        Panel(
            response.answer,
            title=f"Answer ({status} | {response.latency_ms:.1f} ms)",
            border_style="cyan" if response.grounded else "yellow",
        )
    )

    if response.citations:
        table = Table(title="Retrieved Citations", show_lines=True)
        table.add_column("#", style="bold", width=4)
        table.add_column("Source", style="cyan")
        table.add_column("Score", justify="right", width=8)
        table.add_column("Excerpt")
        for cit in response.citations:
            table.add_row(
                str(cit.source_index),
                cit.filename,
                f"{cit.score:.3f}",
                cit.excerpt,
            )
        console.print(table)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-cli",
        description="RAG From Scratch CLI: ingest documents, query, chat, and evaluate.",
    )
    parser.add_argument(
        "--backend",
        choices=["faiss", "chroma", "scratch"],
        default=None,
        help="Override VECTORSTORE_BACKEND.",
    )
    parser.add_argument(
        "--embeddings",
        choices=["huggingface", "openai", "scratch"],
        default=None,
        help="Override EMBEDDING_PROVIDER.",
    )
    parser.add_argument(
        "--llm",
        choices=["openai", "ollama", "extractive"],
        default=None,
        help="Override LLM_PROVIDER.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_p = subparsers.add_parser("ingest", help="Index documents into the vector store.")
    ingest_p.add_argument("path", type=Path, help="File or directory of documents to index.")
    ingest_p.add_argument(
        "--incremental",
        action="store_true",
        help="Append to an existing vector store instead of rebuilding.",
    )

    query_p = subparsers.add_parser("query", help="Ask a single question against indexed docs.")
    query_p.add_argument("question", type=str, help="Question to answer.")
    query_p.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")

    chat_p = subparsers.add_parser("chat", help="Start an interactive grounded Q&A session.")
    chat_p.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve.")

    eval_p = subparsers.add_parser("evaluate", help="Run retrieval & hallucination benchmark.")
    eval_p.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/sample_docs"),
        help="Directory to ingest before running benchmark cases.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides: dict[str, str] = {}
    if args.backend:
        overrides["vectorstore_backend"] = args.backend
    if args.embeddings:
        overrides["embedding_provider"] = args.embeddings
    if args.llm:
        overrides["llm_provider"] = args.llm

    config = RAGConfig(**overrides)
    pipeline = RAGPipeline(config=config)

    if args.command == "ingest":
        stats = pipeline.ingest_paths(args.path, incremental=args.incremental)
        console.print(
            Panel(
                f"Indexed [bold]{stats.chunks_created}[/bold] chunks from "
                f"[bold]{stats.documents_loaded}[/bold] document(s)\n"
                f"Backend: [cyan]{stats.backend}[/cyan] -> {stats.persist_dir}",
                title="Ingestion Complete",
                border_style="green",
            )
        )
        return 0

    if args.command == "query":
        _print_response(pipeline, args.question, args.top_k)
        return 0

    if args.command == "chat":
        console.print("[bold cyan]Interactive RAG Chat[/bold cyan] (type 'exit' to quit)")
        while True:
            try:
                question = console.input("\n[bold]You:[/bold] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question or question.lower() in {"exit", "quit"}:
                break
            _print_response(pipeline, question, args.top_k)
        return 0

    if args.command == "evaluate":
        if args.data_dir.exists():
            pipeline.ingest_paths(args.data_dir)
        report = evaluate_pipeline(pipeline)
        table = Table(title="RAG Evaluation Report")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right", style="bold")
        table.add_row("Total Cases", str(report.total_cases))
        table.add_row("Passed Cases", f"{report.passed}/{report.total_cases}")
        table.add_row("Hit@K", f"{report.hit_at_k:.3f}")
        table.add_row("MRR", f"{report.mrr:.3f}")
        table.add_row("Keyword Coverage", f"{report.keyword_coverage:.3f}")
        table.add_row("Out-of-Domain Refusal Accuracy", f"{report.refusal_accuracy:.3f}")
        console.print(table)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
