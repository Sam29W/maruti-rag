"""FastAPI backend for the Maruti Suzuki Brochure RAG (M7).

Endpoints:
  GET  /health          - service health
  GET  /models          - indexed brochure models
  GET  /                - serves the phone UI frontend
  POST /ask             - ask a question (rate limited, length limited)
  POST /emi             - EMI + on-road price calculation

No public ingest endpoint. CORS restricted by CORS_ORIGINS env var.
"""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys_path = Path(__file__).resolve().parents[0]
import sys

if str(sys_path) not in sys.path:
    sys.path.insert(0, str(sys_path))

from config import (  # noqa: E402
    ASK_RATE_LIMIT,
    CORS_ORIGINS,
    MAX_QUESTION_LENGTH,
)
from retriever import Retriever  # noqa: E402
from store import Store  # noqa: E402
from rag import Rag  # noqa: E402
from calculator import calculate, CalculatorError  # noqa: E402

app = FastAPI(title="Maruti Suzuki Brochure Q&A")

# ------------------------------------------------------------------ CORS
_origins = [o for o in CORS_ORIGINS if o] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# ------------------------------------------------------------------ static frontend (served from same host)
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


    @app.get("/", include_in_schema=False)
    def frontend_index() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))


# ------------------------------------------------------------------ runtime state
_store: Optional[Store] = None
_rag: Optional[Rag] = None


def _get_store() -> Store:
    global _store
    if _store is None:
        _store = Store(collection="maruti_brochures", persist=True)
    return _store


def _get_rag() -> Rag:
    global _rag
    if _rag is None:
        _rag = Rag(Retriever(_get_store()))
    return _rag


# ------------------------------------------------------------------ rate limiting
_rate_limit_buckets: dict[str, list[float]] = defaultdict(list)


def _rate_limited(client_id: str) -> bool:
    now = time.time()
    window = 60.0
    bucket = _rate_limit_buckets[client_id]
    bucket[:] = [t for t in bucket if now - t < window]
    if len(bucket) >= ASK_RATE_LIMIT:
        return True
    bucket.append(now)
    return False


def _client_id(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ------------------------------------------------------------------ schemas
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH)
    model: Optional[str] = None
    top_k: int = Field(6, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    used_llm: bool
    refusal: bool
    model_filter: Optional[str]
    hits: list[dict] = []


class EmiRequest(BaseModel):
    ex_showroom_price: float
    rto: float = 0
    insurance: float = 0
    other_charges: float = 0
    discount: float = 0
    exchange_value: float = 0
    down_payment: float = 0
    rate: float = 0
    tenure: int


class EmiResponse(BaseModel):
    on_road_price: float
    loan_amount: float
    emi: float
    total_interest: float
    total_amount_payable: float
    label: str


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": _get_store().count()}


@app.get("/models")
def models() -> dict:
    return {"models": Retriever(_get_store()).known_models()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    if _rate_limited(_client_id(request)):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
    rag = _get_rag()
    res = rag.ask(req.question, top_k=req.top_k)
    # Normalize hits to JSON-safe citation info.
    hits_out = []
    for h in res["hits"]:
        m = h.get("metadata", {})
        hits_out.append(
            {
                "model": m.get("model"),
                "page": m.get("page"),
                "section": m.get("section"),
                "feature": m.get("feature"),
                "text": h.get("text", ""),
                "score": round(h.get("score", 0), 4),
            }
        )
    return AskResponse(
        answer=res["answer"],
        used_llm=res["used_llm"],
        refusal=res["refusal"],
        model_filter=res.get("model_filter"),
        hits=hits_out,
    )


@app.post("/emi", response_model=EmiResponse)
def emi(req: EmiRequest) -> EmiResponse:
    try:
        result = calculate(
            ex_showroom_price=req.ex_showroom_price,
            rto=req.rto,
            insurance=req.insurance,
            other_charges=req.other_charges,
            discount=req.discount,
            exchange_value=req.exchange_value,
            down_payment=req.down_payment,
            rate=req.rate,
            tenure=req.tenure,
        )
    except CalculatorError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return EmiResponse(**result)
