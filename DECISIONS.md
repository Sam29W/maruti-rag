# Decisions — Maruti Suzuki Brochure RAG

- pypdf pinned to 4.3.1 instead of 4.2.1 because 4.2.1 does not exist on PyPI (latest 4.x is 4.3.1). Chosen for stability within the 4.x line.
- Parser: section divider rows ("Powertrain", "Safety", etc.) are skipped as records but their text sets the section context for following feature rows. Unreadable cell = "unknown", dash "-" = "no".
- ChromaDB persistent store under ./chroma_db (ignored via .gitignore).
- Embedding model: sentence-transformers/all-MiniLM-L6-v2 via fastembed (CPU).
- Default LLM: Ollama qwen3.5:4b (already installed via `ollama list`).
