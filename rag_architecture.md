# RAG Architecture & Hallucination Reduction

Retrieval-Augmented Generation (RAG) improves Large Language Model (LLM) response accuracy by combining document indexing with semantic search before generation.

## Why RAG Reduces Hallucinations

Standard LLMs rely solely on parametric weights learned during pre-training, which can lead to outdated facts or fabricated statements (hallucinations). RAG reduces hallucinations in LLM outputs by combining external knowledge retrieval, strict context grounding, and inline source citations:

1. **External Knowledge Retrieval**: Relevant context chunks are retrieved dynamically from an indexed knowledge base prior to LLM generation.
2. **Strict Context Grounding**: The retrieval chain instructs the LLM to base answers strictly on the retrieved context and abstain when evidence is missing.
3. **Inline Source Citations**: Every generated claim can be traced back to specific source citations (`[Source 1]`, `[Source 2]`) with similarity scores.

## Supported Vector Stores and Embeddings

This project supports multiple vector stores—including FAISS, ChromaDB, and a pure-NumPy Scratch Cosine Index—for production-ready AI retrieval workflows:
- **FAISS**: High-speed similarity search for dense embeddings.
- **ChromaDB**: Persistent vector database with metadata filtering.
- **Scratch Cosine Index**: Pure NumPy dense cosine similarity index with Maximal Marginal Relevance (MMR).

Supported embedding models include HuggingFace Sentence Transformers (`all-MiniLM-L6-v2`), OpenAI Embeddings (`text-embedding-3-small`), and a local deterministic baseline for offline testing.
