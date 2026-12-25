# Maruti Suzuki Brochure Q&A (RAG)

A showroom salesperson opens a page on their phone and asks a question about a
Maruti Suzuki brochure — e.g. "Which Brezza variants get a 360 camera?" — and
gets a correct answer with the brochure page it came from, or an honest
"I couldn't find that in the indexed brochures." Wrong answers are worse than no
answer.

**Not an official Maruti Suzuki product.** This is an independent RAG demo built
from publicly available official brochure PDFs.

## Repo

https://github.com/Sam29W/maruti-rag

## Architecture

```
frontend/ (index.html, styles.css, app.js)  <-- phone UI, dark, mobile-first
        |
        v (HTTP)
backend/main.py  (FastAPI)  -->  backend/rag.py  -->  backend/retriever.py
                                            -->  ChromaDB + BM25 (RRF merge)
                                            -->  backend/llm.py (Ollama or OpenAI-compatible)
backend/calculator.py  (EMI + on-road price, plain Python, no LLM math)
scripts/  download.py ingest.py ask.py evaluate.py
data/raw/brezza.pdf  (official Maruti Suzuki brochure, git-ignored)
```

Stack: Python 3.11, FastAPI, pdfplumber, pypdf, ChromaDB (persistent),
fastembed (all-MiniLM-L6-v2, CPU), rank-bm25, pytest, plain HTML/CSS/JS. No
LangChain.

## Setup (PowerShell)

```powershell
cd $HOME\projects\maruti-rag
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Configure `.env` (copy `.env.example`). Set at least `OLLAMA_MODEL` to an
installed Ollama model (`ollama list`), or `LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL`
for an OpenAI-compatible API.

Download + ingest the Brezza brochure:

```powershell
python scripts/download.py
python scripts/ingest.py
```

`ingest.py` is safe to run twice (no duplicates).

Run tests:

```powershell
python -m pytest tests/
```

Run the API:

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

Terminal chat:

```powershell
python scripts/ask.py
```

Run evaluation:

```powershell
python scripts/evaluate.py
```

## Evaluation results (M5)

`data/eval.json` holds 31 questions written from the real Brezza brochure text
(variants, tables, dimensions, comparisons, 5 unanswerable). `scripts/evaluate.py`
reports:

| Metric | Result | Target |
|---|---|---|
| Retrieval hit rate | 100% | >= 90% |
| Answer accuracy | 80.8% | >= 80% |
| Refusal accuracy | 5/5 | 5/5 |

All targets met. Real numbers reported; expected answers were never edited to
raise a score.

## Calculator (M6)

Plain Python EMI + on-road price from user-entered ex-showroom price, RTO,
insurance, other charges, discount, exchange value, down payment, rate and
tenure. Handles 0% interest, rejects invalid values, labels output "estimate".
Tested against hand-worked values (`tests/test_m6.py`).

## API (M7)

- `GET /health`, `GET /models`, `POST /ask`, `POST /emi`
- Input validation, question length limit, rate limit on `/ask`
- CORS restricted by `CORS_ORIGINS` env var
- No public ingest endpoint
- Model output rendered as text, never HTML

## Phone UI (M7)

Dark, mobile-first (works at 375px): model filter pills, quick question chips,
answers with page citations linking to the official PDF, EMI tab, loading and
error states.

## Deployment (M8)

One Render service serves both API and frontend. Build step installs dependencies,
runs `scripts/download.py` then `scripts/ingest.py`. LLM keys are set in the
Render dashboard.

A hosted server cannot reach Ollama on your laptop, so deployment needs a hosted
LLM key (`LLM_BASE_URL`/`LLM_API_KEY`/`LLM_MODEL`). Without one, the API shows
retrieved passages with a clear "LLM not reachable" flag.

Render free-plan memory: check after deploy. If it exceeds the free plan, report
it rather than hiding it.

Deploy only if a logged-in Render CLI or token already exists. Otherwise the
exact clicks are: create a new Web Service on Render, connect this repo, use the
`buildCommand`/`startCommand` from `render.yaml`, set the LLM env vars in the
dashboard, and deploy.

## Limitations

- Only Brezza is indexed (Baleno, Fronx, Ertiga, XL6 come after Brezza passes M5).
- Ollama on a laptop CPU is slow (~2+ min per answer); the no-LLM fallback path
  is the production-relevant path.
- Answers are only as good as the brochure text extraction; an unreadable cell
  is "unknown", never "no".
- Not an official Maruti Suzuki product; specs may change — always verify
  against the current brochure.

## License

Internal/demo use only.
