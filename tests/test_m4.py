"""M4 tests: RAG pipeline with a fake LLM (no slow Ollama calls).

Fixtures are FAKE. Tests verify citation-from-metadata, model filtering,
refusal when unsupported, and no-LLM fallback passages.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import rag as rag_mod  # noqa: E402
from retriever import Retriever  # noqa: E402
from store import Store  # noqa: E402


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.last_model = None

    def known_models(self):
        return ["Brezza", "Baleno"]

    def retrieve(self, query, model=None, top_k=6):
        self.last_model = model
        return [h for h in self.hits if (model is None or h["metadata"].get("model") == model)][:top_k]


HIT_BREZZA_360 = {
    "text": "Brezza | Safety | 360 View Camera (HD) | LXi: no | VXi: no | ZXi: no | ZXi+: yes | page 10",
    "metadata": {"model": "Brezza", "page": 10, "section": "Safety", "feature": "360 View Camera (HD)"},
    "score": 0.9,
}
HIT_BREZZA_SUNROOF = {
    "text": "Brezza | Comfort | Electric Sunroof | LXi: no | VXi: no | ZXi: yes | ZXi+: yes | page 11",
    "metadata": {"model": "Brezza", "page": 11, "section": "Comfort", "feature": "Electric Sunroof"},
    "score": 0.9,
}


def test_rag_cites_model_and_page(monkeypatch):
    def fake_generate(system, user, timeout=180):
        return "Only ZXi+ gets it. (Brezza, page 10)", None

    monkeypatch.setattr(rag_mod, "generate", fake_generate)
    retriever = FakeRetriever([HIT_BREZZA_360])
    rag = rag_mod.Rag(retriever)
    res = rag.ask("Which Brezza variants get a 360 camera?", top_k=6)
    assert res["used_llm"] is True
    assert res["refusal"] is False
    assert "ZXi+" in res["answer"]
    assert "page 10" in res["answer"]
    assert retriever.last_model == "Brezza"  # model named -> filtered


def test_rag_refusal_when_unsupported(monkeypatch):
    def fake_generate(system, user, timeout=180):
        return "I couldn't find that in the indexed brochures.", None

    monkeypatch.setattr(rag_mod, "generate", fake_generate)
    retriever = FakeRetriever([HIT_BREZZA_SUNROOF])  # sunroof != 360 camera
    rag = rag_mod.Rag(retriever)
    res = rag.ask("Which Brezza variants get a 360 camera?", top_k=6)
    assert res["refusal"] is True
    assert "couldn't find that" in res["answer"]


def test_rag_no_llm_shows_passages_with_flag(monkeypatch):
    monkeypatch.setattr(rag_mod, "generate", lambda *a, **k: ("", "LLM down"))
    retriever = FakeRetriever([HIT_BREZZA_360])
    rag = rag_mod.Rag(retriever)
    res = rag.ask("360 camera", top_k=6)
    assert res["used_llm"] is False
    assert "[LLM not reachable]" in res["answer"]
    assert "360 View Camera" in res["answer"]


def test_rag_no_hits_refusal(monkeypatch):
    monkeypatch.setattr(rag_mod, "generate", lambda *a, **k: ("", "LLM down"))
    retriever = FakeRetriever([])
    rag = rag_mod.Rag(retriever)
    res = rag.ask("anything", top_k=6)
    assert res["refusal"] is True
    assert res["answer"] == "I couldn't find that in the indexed brochures."
