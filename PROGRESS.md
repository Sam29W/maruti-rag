# Maruti Suzuki Brochure Q&A (RAG) — Progress

Status: M8 docs complete → finalizing

## Done
- M1: layout, .venv (Python 3.11.9), config, repo Sam29W/maruti-rag pushed
- M2: backend/parser.py — page-by-page text + table extraction via pdfplumber; verified on real Brezza brochure
- M3: chunker/store/retriever — RRF, model filtering, idempotent ingest
- M4: llm.py (Ollama + OpenAI-compatible), rag.py (strict system prompt, metadata-only citations, refusal, no-LLM fallback), scripts/ask.py, scripts/ingest.py
- M5: data/eval.json (31 questions), scripts/evaluate.py — retrieval 100%, answers 80.8%, refusals 5/5
- M6: backend/calculator.py — EMI + on-road price, hand-worked test values
- M7: backend/main.py (FastAPI /health /models /ask /emi), frontend/index.html + styles.css + app.js (dark mobile-first phone UI), render.yaml
- M8: README (problem, architecture, PowerShell setup, eval results, limitations, not-official disclaimer)
- All 20 tests pass; everything pushed to GitHub

## Next (optional)
- None planned. M8 complete.

## Environment notes
- Python 3.11.9; Ollama qwen3.5:4b slow on CPU (~143s/q); no-LLM fallback is production-relevant
- Stray empty dir `{backend,scripts,frontend,data}` present (rm blocked by sandbox classifier); harmless

## Commands
- cd $HOME/projects/maruti-rag
- .venv\Scripts\activate.bat
- python -m pytest tests/
- python scripts/evaluate.py
- uvicorn backend.main:app --host 127.0.0.1 --port 8765
