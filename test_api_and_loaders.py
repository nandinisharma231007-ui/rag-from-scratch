"""Tests for document loaders and FastAPI routes."""

from pathlib import Path

from fastapi.testclient import TestClient

from rag_from_scratch.api import create_app
from rag_from_scratch.ingestion.loaders import load_documents


def test_load_documents_reads_json_and_markdown(tmp_path: Path) -> None:
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Title\nRAG combines indexing and semantic search.", encoding="utf-8")

    json_file = tmp_path / "records.json"
    json_file.write_text(
        '[{"title": "Doc1", "text": "FAISS indexes dense vectors efficiently."}]',
        encoding="utf-8",
    )

    docs = load_documents(tmp_path)
    assert len(docs) == 2
    filenames = {d.metadata["filename"] for d in docs}
    assert filenames == {"notes.md", "records.json"}


def test_fastapi_health_and_query_flow(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VECTORSTORE_BACKEND", "scratch")
    monkeypatch.setenv("VECTORSTORE_DIR", str(tmp_path / "vs"))
    monkeypatch.setenv("EMBEDDING_PROVIDER", "scratch")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.20")

    from rag_from_scratch.api import get_pipeline

    get_pipeline.cache_clear()
    client = TestClient(create_app())

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    sample_dir = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
    ingest_resp = client.post("/ingest", json={"path": str(sample_dir)})
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["documents_loaded"] == 3

    query_resp = client.post(
        "/query",
        json={"question": "What vector stores are supported?"},
    )
    assert query_resp.status_code == 200
    payload = query_resp.json()
    assert payload["grounded"] is True
    assert len(payload["citations"]) >= 1
    get_pipeline.cache_clear()
