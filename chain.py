"""LangChain LCEL retrieval chain with strict grounding and source citations."""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.retrieval.retriever import RetrievedChunk, SemanticRetriever

ABSTENTION_MESSAGE = (
    "I don't have enough verified information in the indexed knowledge base "
    "to answer this question reliably."
)

GROUNDED_SYSTEM_PROMPT = """You are a precise, truthful AI assistant operating inside a Retrieval-Augmented Generation (RAG) system.

Follow these strict rules:
1. Answer the user's question ONLY using the facts explicitly stated in the Context below.
2. Do NOT use outside knowledge, assumptions, or extrapolate beyond the Context.
3. Cite supporting facts inline using bracketed source tags like [Source 1] or [Source 2].
4. If the Context does not contain enough information to answer the question, respond with:
   "I don't have enough verified information in the indexed knowledge base to answer this question reliably."

Context:
{context}"""


class Citation(BaseModel):
    """Structured citation pointing back to a retrieved source chunk."""

    source_index: int
    source: str
    filename: str
    chunk_id: str
    score: float
    excerpt: str


class RAGResponse(BaseModel):
    """Final response returned by the RAG retrieval chain."""

    question: str
    answer: str
    grounded: bool
    citations: list[Citation] = Field(default_factory=list)
    latency_ms: float = 0.0


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered source blocks for the LLM prompt."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {idx}] (file={chunk.filename}, score={chunk.score:.3f})\n"
            f"{chunk.document.page_content}"
        )
    return "\n\n".join(blocks)


def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    citations: list[Citation] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = " ".join(chunk.document.page_content.split())
        excerpt = text[:240] + ("..." if len(text) > 240 else "")
        citations.append(
            Citation(
                source_index=idx,
                source=chunk.source,
                filename=chunk.filename,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                excerpt=excerpt,
            )
        )
    return citations


def _extractive_grounded_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    """Offline deterministic answer synthesizer grounded in retrieved sentences."""
    q_terms = {
        tok
        for tok in re.findall(r"[a-z0-9]+", question.lower())
        if len(tok) > 2
    }

    scored_sentences: list[tuple[float, int, str]] = []
    seen_sentences: set[str] = set()

    for idx, chunk in enumerate(chunks, start=1):
        sentences = re.split(r"(?<=[.!?])\s+|\n+", chunk.document.page_content.strip())
        for sent in sentences:
            cleaned = sent.strip().lstrip("#-* ").strip()
            if len(cleaned) < 20 or cleaned.lower() in seen_sentences:
                continue
            s_terms = set(re.findall(r"[a-z0-9]+", cleaned.lower()))
            overlap = len(q_terms & s_terms)
            score = (overlap / max(len(q_terms), 1)) + (0.25 * chunk.score)
            seen_sentences.add(cleaned.lower())
            scored_sentences.append((score, idx, cleaned))

    if not scored_sentences:
        return ABSTENTION_MESSAGE

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    top_sentences = scored_sentences[:3]
    lines = [f"{sent} [Source {src_idx}]" for _, src_idx, sent in top_sentences]
    return " ".join(lines)


def create_llm(config: RAGConfig) -> Any:
    """Instantiate the configured LangChain chat model (or extractive fallback)."""
    provider = config.llm_provider

    if provider == "extractive":
        return None

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.openai_model,
            temperature=config.temperature,
            api_key=config.openai_api_key,
        )

    if provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            model=config.ollama_model,
            base_url=config.ollama_base_url,
            temperature=config.temperature,
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


class GroundedRAGChain:
    """End-to-end LangChain LCEL retrieval chain with hallucination guardrails."""

    def __init__(self, retriever: SemanticRetriever, config: RAGConfig) -> None:
        self.retriever = retriever
        self.config = config
        self.llm = create_llm(config)
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", GROUNDED_SYSTEM_PROMPT),
                ("human", "{question}"),
            ]
        )

        if self.llm is not None:
            self._lcel_chain = (
                {
                    "context": RunnableLambda(lambda x: format_context(x["chunks"])),
                    "question": RunnableLambda(lambda x: x["question"]),
                }
                | self.prompt
                | self.llm
                | StrOutputParser()
            )
        else:
            self._lcel_chain = None

    def invoke(
        self,
        question: str,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> RAGResponse:
        """Retrieve relevant context and generate a cited, grounded response."""
        started = time.perf_counter()
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        chunks = self.retriever.retrieve(
            query=cleaned_question,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        if not chunks:
            elapsed = (time.perf_counter() - started) * 1000.0
            return RAGResponse(
                question=cleaned_question,
                answer=ABSTENTION_MESSAGE,
                grounded=False,
                citations=[],
                latency_ms=round(elapsed, 2),
            )

        if self._lcel_chain is not None:
            answer = self._lcel_chain.invoke(
                {"question": cleaned_question, "chunks": chunks}
            ).strip()
        else:
            answer = _extractive_grounded_answer(cleaned_question, chunks)

        is_refusal = ABSTENTION_MESSAGE.lower() in answer.lower()
        elapsed = (time.perf_counter() - started) * 1000.0
        return RAGResponse(
            question=cleaned_question,
            answer=answer,
            grounded=not is_refusal,
            citations=_build_citations(chunks) if not is_refusal else [],
            latency_ms=round(elapsed, 2),
        )
