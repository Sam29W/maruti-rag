# Maruti Suzuki Brochure Q&A (RAG) — Progress

Status: M5 evaluation in progress

## Done
- M1: layout, .venv (Python 3.11.9), config, repo Sam29W/maruti-rag pushed, clean tree
- M2: backend/parser.py — page-by-page text + table extraction via pdfplumber; verified on real Brezza brochure (360 camera: ZXi+ only, page 10)
- M3: chunker/store/retriever — RRF, model filtering, idempotent ingest; tests 5 pass
- M4: llm.py (Ollama + OpenAI-compatible), rag.py (strict system prompt, metadata-only citations, refusal, no-LLM fallback), scripts/ask.py terminal chat, scripts/ingest.py idempotent; tests 4 pass; LLM verified working end-to-end (correct answer + citation). Ollama CPU very slow (~143s/q), so fallback path is production-relevant.
- All 9 tests pass; pushed to GitHub.

## Next (M5 evaluation)
- Extract full Brezza brochure text (pages 2-11) to write accurate eval questions
- data/eval.json: 30+ questions with expected answer + page (variants, tables, dimensions, comparisons, 5 unanswerable)
- scripts/evaluate.py: retrieval hit rate, answer accuracy, refusal accuracy
- Targets: 90% retrieval, 80% answers, 5/5 refusals

## Environment notes
- Python 3.11.9 (3.14/3.15 lack chromadb wheels); Ollama qwen3.5:4b slow on CPU
- Stray empty dir `{backend,scripts,frontend,data}` present (rm blocked by sandbox classifier); harmless

## Commands
- cd $HOME/projects/maruti-rag
- .venv\Scripts\activate.bat
- python -m pytest tests/
