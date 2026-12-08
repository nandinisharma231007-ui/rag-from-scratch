"""Evaluation metrics for retrieval quality and hallucination prevention."""

from __future__ import annotations

from dataclasses import dataclass

from rag_from_scratch.pipeline import RAGPipeline


@dataclass(frozen=True)
class EvalCase:
    """A single RAG evaluation benchmark example."""

    question: str
    expected_source: str | None = None
    expected_keywords: tuple[str, ...] = ()
    should_abstain: bool = False


@dataclass(frozen=True)
class EvalReport:
    """Aggregated retrieval and hallucination-guard evaluation metrics."""

    total_cases: int
    hit_at_k: float
    mrr: float
    keyword_coverage: float
    refusal_accuracy: float
    passed: int


DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        question="How does RAG reduce hallucinations in LLM outputs?",
        expected_source="rag_architecture.md",
        expected_keywords=("context", "retrieval", "hallucinations"),
        should_abstain=False,
    ),
    EvalCase(
        question="Which vector stores are supported in this project?",
        expected_source="rag_architecture.md",
        expected_keywords=("faiss", "chromadb"),
        should_abstain=False,
    ),
    EvalCase(
        question="What is the remote work stipend and PTO policy?",
        expected_source="company_handbook.md",
        expected_keywords=("pto", "stipend"),
        should_abstain=False,
    ),
    EvalCase(
        question="Who won the 1998 FIFA World Cup final?",
        expected_source=None,
        expected_keywords=(),
        should_abstain=True,
    ),
]


def evaluate_pipeline(
    pipeline: RAGPipeline,
    cases: list[EvalCase] | None = None,
    top_k: int = 4,
) -> EvalReport:
    """Evaluate retrieval accuracy, keyword grounding, and out-of-domain refusal."""
    benchmark = cases or DEFAULT_EVAL_CASES
    if not benchmark:
        raise ValueError("Evaluation cases cannot be empty.")

    answerable = [c for c in benchmark if not c.should_abstain]
    unanswerable = [c for c in benchmark if c.should_abstain]

    hits = 0
    reciprocal_ranks: list[float] = []
    keyword_scores: list[float] = []
    refusal_correct = 0
    passed = 0

    for case in benchmark:
        response = pipeline.query(case.question, top_k=top_k)

        if case.should_abstain:
            if not response.grounded:
                refusal_correct += 1
                passed += 1
            continue

        retrieved_files = [c.filename for c in response.citations]
        if case.expected_source and case.expected_source in retrieved_files:
            hits += 1
            rank = retrieved_files.index(case.expected_source) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

        answer_lower = response.answer.lower()
        if case.expected_keywords:
            matched = sum(1 for kw in case.expected_keywords if kw.lower() in answer_lower)
            kw_score = matched / len(case.expected_keywords)
        else:
            kw_score = 1.0 if response.grounded else 0.0
        keyword_scores.append(kw_score)

        source_ok = (case.expected_source is None) or (
            case.expected_source in retrieved_files
        )
        if response.grounded and source_ok and kw_score >= 0.5:
            passed += 1

    hit_at_k = hits / len(answerable) if answerable else 1.0
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 1.0
    avg_kw = sum(keyword_scores) / len(keyword_scores) if keyword_scores else 1.0
    refusal_acc = refusal_correct / len(unanswerable) if unanswerable else 1.0

    return EvalReport(
        total_cases=len(benchmark),
        hit_at_k=round(hit_at_k, 3),
        mrr=round(mrr, 3),
        keyword_coverage=round(avg_kw, 3),
        refusal_accuracy=round(refusal_acc, 3),
        passed=passed,
    )
