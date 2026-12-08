"""Streamlit interactive UI for RAG From Scratch."""

from __future__ import annotations

from pathlib import Path
import tempfile

import streamlit as st

from rag_from_scratch.config import RAGConfig
from rag_from_scratch.pipeline import RAGPipeline

st.set_page_config(page_title="RAG From Scratch", page_icon="🔎", layout="wide")
st.title("🔎 RAG From Scratch")
st.caption(
    "Semantic search + grounded LangChain retrieval chains to improve AI accuracy "
    "and reduce LLM hallucinations."
)

with st.sidebar:
    st.header("Configuration")
    backend = st.selectbox("Vector Store", ["faiss", "chroma", "scratch"], index=0)
    emb_provider = st.selectbox(
        "Embedding Provider", ["huggingface", "openai", "scratch"], index=0
    )
    llm_provider = st.selectbox(
        "LLM Provider", ["openai", "ollama", "extractive"], index=2
    )
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=4)
    threshold = st.slider(
        "Similarity Threshold (Hallucination Gate)",
        min_value=0.0,
        max_value=0.9,
        value=0.25,
        step=0.05,
    )

    st.divider()
    st.subheader("Index Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload .txt, .md, .pdf, or .json files",
        accept_multiple_files=True,
        type=["txt", "md", "pdf", "json", "jsonl"],
    )
    if st.button("Index Sample Docs", use_container_width=True):
        cfg = RAGConfig(
            vectorstore_backend=backend,
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            top_k=top_k,
            similarity_threshold=threshold,
        )
        pipeline = RAGPipeline(config=cfg)
        stats = pipeline.ingest_paths(Path("data/sample_docs"))
        st.session_state["pipeline"] = pipeline
        st.success(
            f"Indexed {stats.chunks_created} chunks from {stats.documents_loaded} docs."
        )

    if uploaded_files and st.button("Index Uploaded Files", use_container_width=True):
        cfg = RAGConfig(
            vectorstore_backend=backend,
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            top_k=top_k,
            similarity_threshold=threshold,
        )
        pipeline = RAGPipeline(config=cfg)
        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_paths: list[Path] = []
            for up in uploaded_files:
                dest = Path(tmp_dir) / up.name
                dest.write_bytes(up.getvalue())
                saved_paths.append(dest)
            stats = pipeline.ingest_paths(saved_paths)
        st.session_state["pipeline"] = pipeline
        st.success(f"Indexed {stats.chunks_created} chunks from uploaded files.")

question = st.text_input(
    "Ask a question about your indexed documents:",
    placeholder="e.g., How does semantic search reduce hallucinations?",
)

if question:
    pipeline: RAGPipeline | None = st.session_state.get("pipeline")
    if pipeline is None:
        cfg = RAGConfig(
            vectorstore_backend=backend,
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            top_k=top_k,
            similarity_threshold=threshold,
        )
        pipeline = RAGPipeline(config=cfg)

    try:
        response = pipeline.query(question, top_k=top_k, score_threshold=threshold)
        if response.grounded:
            st.success(f"Grounded Answer ({response.latency_ms:.1f} ms)")
        else:
            st.warning(f"Abstained to avoid hallucination ({response.latency_ms:.1f} ms)")

        st.markdown(response.answer)

        if response.citations:
            st.subheader("Source Citations")
            for cit in response.citations:
                with st.expander(
                    f"[Source {cit.source_index}] {cit.filename} (similarity: {cit.score:.3f})"
                ):
                    st.write(cit.excerpt)
                    st.caption(f"Chunk ID: `{cit.chunk_id}` | Path: `{cit.source}`")
    except FileNotFoundError:
        st.error("No vector store found yet. Click 'Index Sample Docs' or upload files first.")
