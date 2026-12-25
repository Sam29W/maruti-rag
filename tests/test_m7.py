"""Tests for the M7 FastAPI endpoints (health, models, emi, ask with fake LLM)."""

from fastapi.testclient import TestClient  # noqa: E402

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import main as main_mod  # noqa: E402
import rag as rag_mod  # noqa: E402


def _fake_generate(system, user, timeout=180):
    if "360" in user and "camera" in user:
        return "ZXi+ only. (Brezza, page 10)", None
    return "I couldn't find that in the indexed brochures.", None


def test_health_models_emi():
    rag_mod.generate = _fake_generate
    client = TestClient(main_mod.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    r = client.get("/models")
    assert r.status_code == 200
    assert "Brezza" in r.json()["models"]
    r = client.post("/emi", json={
        "ex_showroom_price": 1000000, "down_payment": 200000,
        "rate": 8.5, "tenure": 60,
    })
    assert r.status_code == 200, r.text
    assert r.json()["emi"] > 0


def test_ask_citation():
    rag_mod.generate = _fake_generate
    client = TestClient(main_mod.app)
    r = client.post("/ask", json={"question": "Which Brezza variants get a 360 camera?", "top_k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "ZXi+" in body["answer"]
    assert "page 10" in body["answer"]
    assert body["model_filter"] == "Brezza"
    assert len(body["hits"]) >= 1
    assert body["hits"][0]["model"] == "Brezza"


def test_ask_overlength_rejected():
    client = TestClient(main_mod.app)
    r = client.post("/ask", json={"question": "x" * 600})
    assert r.status_code == 422


def test_emi_invalid_rejected():
    client = TestClient(main_mod.app)
    r = client.post("/emi", json={"ex_showroom_price": -1000, "rate": 0, "tenure": 12})
    assert r.status_code == 400
