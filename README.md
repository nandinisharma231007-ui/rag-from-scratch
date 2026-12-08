# RAG From Scratch

A modular, production-ready **Retrieval-Augmented Generation (RAG)** system built from scratch using **LangChain**, **FAISS / ChromaDB**, **Embedding Models**, **Retrieval Chains**, and **LLM Integration** — designed to improve response accuracy and reduce hallucinations through grounded semantic search.

---

## ✨ What This Project Does

- **Combines document indexing with semantic search**: Loads `.txt`, `.md`, `.pdf`, and `.json` files, splits them into overlapping context-preserving chunks, and indexes dense vector embeddings.
- **Retrieves relevant context before LLM generation**: Performs top-$k$ cosine similarity search with configurable relevance thresholding (`score_threshold`) and Maximal Marginal Relevance (MMR) deduplication.
- **Improves response accuracy & reduces hallucinations**: Enforces strict context-grounded prompting, attaches source citations (`[Source: filename]`), and abstains gracefully when no relevant evidence exists in the knowledge base.
- **Supports production-ready AI retrieval workflows**: Includes a Python SDK (`RAGPipeline`), Rich CLI, FastAPI REST API, Streamlit Web UI, evaluation suite, and GitHub Actions CI.
- **Inspectable "From Scratch" + Production Backends**: Includes both a pure-Python/NumPy from-scratch chunker, embedding baseline, and cosine-similarity vector index *alongside* LangChain LCEL chains, FAISS, ChromaDB, HuggingFace Sentence Transformers, OpenAI, and Ollama integrations.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Documents (.md, .txt, .pdf, .json)"] --> B["Document Loader & Chunker"]
    B --> C["Embedding Model (HuggingFace / OpenAI / Scratch)"]
    C --> D["Vector Store (FAISS / ChromaDB / Scratch Cosine Index)"]

    Q["User Query"] --> E["Query Embedding"]
    E --> D
    D -->|"Top-K Relevant Chunks + Similarity Scores"| F{"Relevance Gate (Score >= Threshold?)"}
    F -->|"No"| G["Safe Refusal (Avoids Hallucination)"]
    F -->|"Yes"| H["LangChain LCEL Grounded Retrieval Chain"]
    H --> I["LLM (OpenAI / Ollama / Extractive Fallback)"]
    I --> J["Grounded Answer + Source Citations"]
```

---

## 🧰 Tech Stack

| Layer | Technologies |
| --- | --- |
| **Orchestration** | LangChain (`langchain-core` LCEL, `langchain-community`, `langchain-text-splitters`) |
| **Vector Stores** | FAISS (`faiss-cpu`), ChromaDB (`chromadb`), plus a custom NumPy/pure-Python cosine index |
| **Embeddings** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`), OpenAI (`text-embedding-3-small`), plus a deterministic local TF-IDF/hash embedding model |
| **LLM Integration** | OpenAI (`ChatOpenAI`), Ollama (`ChatOllama` for local models), plus an offline extractive fallback for zero-key testing |
| **Interfaces** | Rich CLI, FastAPI + Uvicorn REST API, Streamlit interactive UI |
| **Configuration & Quality** | Pydantic v2 Settings, Pytest, Ruff, GitHub Actions CI |

---

## 📁 Project Structure

```text
.
├── .github/workflows/ci.yml        # Automated lint + test workflow
├── data/
│   └── sample_docs/                # Curated markdown docs for immediate testing
├── scripts/
│   └── run_demo.py                 # End-to-end quickstart demonstration
├── src/rag_from_scratch/
│   ├── config.py                   # Pydantic settings (.env driven)
│   ├── pipeline.py                 # High-level RAGPipeline orchestrator
│   ├── cli.py                      # Rich CLI (ingest, query, chat, evaluate)
│   ├── api.py                      # FastAPI server (/health, /ingest, /query)
│   ├── app.py                      # Streamlit interactive web UI
│   ├── ingestion/
│   │   ├── loaders.py              # Multi-format document loaders
│   │   └── chunker.py              # From-scratch & LangChain recursive chunkers
│   ├── embeddings/
│   │   └── factory.py              # HuggingFace, OpenAI, and Scratch embeddings
│   ├── vectorstore/
│   │   ├── scratch_index.py        # Pure-Python/NumPy cosine similarity index
│   │   └── store.py                # Unified FAISS / ChromaDB / Scratch manager
│   ├── retrieval/
│   │   ├── retriever.py            # Top-K, score-threshold, and MMR retrieval
│   │   └── chain.py                # LangChain LCEL grounded RAG chain + citations
│   └── evaluation/
│       └── metrics.py              # Context recall, groundedness, and refusal checks
├── tests/                          # Unit & end-to-end tests
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/rag-from-scratch.git
cd rag-from-scratch

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> Or install directly from `requirements.txt`:
> ```bash
> pip install -r requirements.txt
> ```

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` to choose your stack:
- **Local / Free (HuggingFace + FAISS + Ollama)**:
  ```env
  EMBEDDING_PROVIDER=huggingface
  VECTORSTORE_BACKEND=faiss
  LLM_PROVIDER=ollama
  OLLAMA_MODEL=llama3.2
  ```
- **OpenAI + ChromaDB**:
  ```env
  EMBEDDING_PROVIDER=openai
  VECTORSTORE_BACKEND=chroma
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sk-...
  ```
- **Zero-dependency Offline Demo Mode** (works without API keys or downloading weights):
  ```env
  EMBEDDING_PROVIDER=scratch
  VECTORSTORE_BACKEND=scratch
  LLM_PROVIDER=extractive
  ```

### 3. Run the End-to-End Demo

```bash
python scripts/run_demo.py
```

### 4. Use the CLI

```bash
# 1. Index the sample knowledge base
python -m rag_from_scratch.cli ingest data/sample_docs

# 2. Ask a grounded question
python -m rag_from_scratch.cli query "How does semantic search reduce hallucinations?"

# 3. Start an interactive chat session
python -m rag_from_scratch.cli chat

# 4. Run retrieval & hallucination-guard evaluation
python -m rag_from_scratch.cli evaluate
```

### 5. Launch the REST API (FastAPI)

```bash
uvicorn rag_from_scratch.api:app --reload --port 8000
```

Example request:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What vector stores are supported?", "top_k": 4}'
```

### 6. Launch the Web UI (Streamlit)

```bash
streamlit run src/rag_from_scratch/app.py
```

---

## 🛡️ How This System Reduces Hallucinations

1. **Semantic Relevance Gating**: Retrieved chunks below `SIMILARITY_THRESHOLD` are discarded before reaching the prompt.
2. **Strict Grounding System Prompt**: The LCEL prompt instructs the LLM to answer *only* using retrieved context and explicitly refuse when evidence is missing.
3. **Inline Source Citations**: Every answer returns structured citations (`source`, `chunk_id`, `score`, and `excerpt`) so users can audit claims.
4. **Automated Evaluation**: `evaluation/metrics.py` measures Hit@K, Mean Reciprocal Rank (MRR), citation coverage, and out-of-domain refusal rate.

---

## 🧪 Running Tests

```bash
pytest -v
```

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
