"""Document loading utilities for text, Markdown, PDF, and JSON files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".json", ".jsonl"}


def _build_doc_id(source: str, page: int | None = None) -> str:
    raw = f"{source}::page={page}" if page is not None else source
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _load_text_file(path: Path) -> list[Document]:
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    return [
        Document(
            page_content=content,
            metadata={
                "source": str(path),
                "filename": path.name,
                "file_type": path.suffix.lower().lstrip("."),
                "doc_id": _build_doc_id(str(path)),
            },
        )
    ]


def _load_pdf_file(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to load PDF files. Install it with `pip install pypdf`."
        ) from exc

    reader = PdfReader(str(path))
    docs: list[Document] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "file_type": "pdf",
                    "page": page_idx,
                    "doc_id": _build_doc_id(str(path), page=page_idx),
                },
            )
        )
    return docs


def _load_json_file(path: Path) -> list[Document]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    records: list[dict] = []
    if path.suffix.lower() == ".jsonl":
        for line in raw_text.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    else:
        parsed = json.loads(raw_text)
        records = parsed if isinstance(parsed, list) else [parsed]

    docs: list[Document] = []
    for idx, record in enumerate(records):
        if isinstance(record, dict):
            text = str(
                record.get("text")
                or record.get("content")
                or record.get("body")
                or json.dumps(record, ensure_ascii=False)
            ).strip()
            title = record.get("title")
        else:
            text = str(record).strip()
            title = None

        if not text:
            continue
        metadata: dict = {
            "source": str(path),
            "filename": path.name,
            "file_type": path.suffix.lower().lstrip("."),
            "record_index": idx,
            "doc_id": _build_doc_id(f"{path}#{idx}"),
        }
        if title:
            metadata["title"] = str(title)
        docs.append(Document(page_content=text, metadata=metadata))
    return docs


def load_file(path: str | Path) -> list[Document]:
    """Load a single supported document into LangChain `Document` objects."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Document file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{suffix}' for {file_path}. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if suffix in {".txt", ".md", ".markdown"}:
        return _load_text_file(file_path)
    if suffix == ".pdf":
        return _load_pdf_file(file_path)
    return _load_json_file(file_path)


def load_documents(paths: str | Path | Iterable[str | Path]) -> list[Document]:
    """Load all supported documents from a file, directory, or list of paths."""
    if isinstance(paths, (str, Path)):
        target_list = [Path(paths)]
    else:
        target_list = [Path(p) for p in paths]

    documents: list[Document] = []
    for target in target_list:
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")
        if target.is_file():
            documents.extend(load_file(target))
        elif target.is_dir():
            for file_path in sorted(target.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    documents.extend(load_file(file_path))
    return documents
