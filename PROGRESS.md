# Maruti Suzuki Brochure Q&A (RAG) — Progress

Status: M6 calculator in progress

## Done
- M1: layout, .venv (Python 3.11.9), config, repo Sam29W/maruti-rag pushed, clean tree
- M2: backend/parser.py — page-by-page text + table extraction via pdfplumber; verified on real Brezza brochure (360 camera: ZXi+ only, page 10)
- M3: chunker/store/retriever — RRF, model filtering, idempotent ingest; tests pass
- M4: llm.py (Ollama + OpenAI-compatible), rag.py (strict system prompt, metadata-only citations, refusal, no-LLM fallback), scripts/ask.py terminal chat, scripts/ingest.py idempotent; tests pass; LLM verified end-to-end
- M5: data/eval.json (31 questions from real brochure text), scripts/evaluate.py — retrieval 100%, answers 80.8%, refusals 5/5. All targets met. Pushed.

## Next (M6 calculator)
- backend/calculator.py: plain Python EMI + on-road price from ex-showroom,
  RTO, insurance, other charges, discount, exchange value, down payment,
  rate, tenure. Handle 0% interest, reject invalid values, label estimate.
  Test against hand-worked values.
- tests for calculator.

## Next (M7 API + phone UI)
- backend/main.py: GET /health, /models, POST /ask, /emi; validation, rate
  limit /ask, CORS by env, no public ingest.
- frontend/index.html + styles.css + app.js: dark mobile-first, model filter
  pills, quick chips, answers with page citations linking to official PDF,
  EMI tab, loading/error states. Render output as text not HTML.

## Next (M8 docs/deployment)
- README, render.yaml, limitations, not-official disclaimer.

## Environment notes
- Python 3.11.9; Ollama qwen3.5:4b slow on CPU (~143s/q); fallback path matters
- Stray empty dir `{backend,scripts,frontend,data}` present (rm blocked); harmless

## Commands
- cd $HOME/projects/maruti-rag
- .venv\Scripts\activate.bat
- python -m pytest tests/
- python scripts/evaluate.py
