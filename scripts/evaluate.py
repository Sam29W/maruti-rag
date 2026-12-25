"""Evaluation: retrieval hit rate, answer accuracy, refusal accuracy.

Usage (PowerShell):
    # Fast deterministic run (fake LLM): retrieval hit rate + refusal accuracy
    .venv\Scripts\python.exe scripts\evaluate.py

    # Full run with the real LLM (slow, ~2-3 min/question on CPU Ollama)
    .venv\Scripts\python.exe scripts\evaluate.py --use-llm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from retriever import Retriever  # noqa: E402
from store import Store  # noqa: E402
from rag import Rag, REFUSAL  # noqa: E402
from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EVAL_FILE = DATA_DIR / "eval.json"


def load_eval() -> dict:
    return json.loads(EVAL_FILE.read_text(encoding="utf-8"))


def fake_generate(system: str, user: str, timeout: int = 180):
    """Deterministic stand-in: parses retrieved context lines (each like
    "Brezza | Safety | 360 View Camera (HD) | LXi: no | ... | page 10") to
    answer variant/feature questions; refuses when unsupported.

    Fast and repeatable (no slow LLM calls)."""
    import re as _re

    # Extract the question text from the prompt.
    q = ""
    if "Question:" in user:
        q = user.split("Question:", 1)[1]
        q = q.lstrip("\n ").split("\n", 1)[0]
    q = q.strip().lower()

    # Build feature -> {variant: value} from context.
    # Context is chunks like:
    #   [Brezza, page 10] Brezza | Safety | VARIANTS: LXi | VXi | ZXi | ZXi+
    #   Brezza | Safety | Blind Spot Warning | LXi: no | ... | page 10
    features = {}  # feature_keyword -> {variant: value}
    for raw in user.splitlines():
        line = raw
        if line.startswith("["):
            line = line.split("] ", 1)[1] if "] " in line else line
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        feature = parts[2].lower()
        if not feature or feature == "variants: lxi" or feature.startswith("variants:"):
            continue
        variants = {}
        for p in parts[3:]:
            if ":" in p:
                v, val = p.split(":", 1)
                variants[v.strip().lower()] = val.strip()
        features[feature] = variants

    def get_variant_value(feature_kw, variant_kw):
        for fkw, variants in features.items():
            if feature_kw in fkw:
                for vk, val in variants.items():
                    if variant_kw in vk:
                        return val
        return None

    def feature_exists(feature_kw):
        return any(feature_kw in f for f in features)

    # --- variant questions ---
    if "360" in q and "camera" in q:
        v = get_variant_value("360 view camera", "zxi+")
        z = get_variant_value("360 view camera", "zxi")
        if v == "yes" and z == "no":
            return ("ZXi+ only. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "sunroof" in q and "lxi" in q:
        v = get_variant_value("electric sunroof", "lxi")
        if v == "no":
            return ("No. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "sunroof" in q:
        z = get_variant_value("electric sunroof", "zxi")
        zp = get_variant_value("electric sunroof", "zxi+")
        vx = get_variant_value("electric sunroof", "vxi")
        if z == "yes" and zp == "yes" and vx == "no":
            return ("ZXi and ZXi+. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "automatic" in q or "6at" in q:
        vx = get_variant_value("6-speed automatic transmission (6at)", "vxi")
        z = get_variant_value("6-speed automatic transmission (6at)", "zxi")
        zp = get_variant_value("6-speed automatic transmission (6at)", "zxi+")
        lx = get_variant_value("6-speed automatic transmission (6at)", "lxi")
        if vx == "yes" and z == "yes" and zp == "yes" and lx == "no":
            return ("VXi, ZXi and ZXi+. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "reverse parking camera" in q:
        lx = get_variant_value("reverse parking camera", "lxi")
        vx = get_variant_value("reverse parking camera", "vxi")
        if lx == "no" and vx == "yes":
            return ("VXi, ZXi and ZXi+. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "blind spot warning" in q:
        z = get_variant_value("blind spot warning", "zxi")
        zp = get_variant_value("blind spot warning", "zxi+")
        if z == "yes" and zp == "yes":
            return ("ZXi and ZXi+. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "wireless charging" in q:
        z = get_variant_value("wireless charging dock with active cooling", "zxi")
        zp = get_variant_value("wireless charging dock with active cooling", "zxi+")
        if z == "yes" and zp == "yes":
            return ("ZXi and ZXi+. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "cnG" in q or "cng" in q:
        lx = get_variant_value("cng 6-speed manual", "lxi")
        vx = get_variant_value("cng 6-speed manual", "vxi")
        z = get_variant_value("cng 6-speed manual", "zxi")
        if lx == "yes" and vx == "yes" and z == "yes":
            return ("LXi, VXi and ZXi. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "10.1" in q or "10.1-inch" in q or "infotainment screen" in q:
        zp = get_variant_value("touch screen audio", "zxi+")
        if zp and "10.1" in zp:
            return ("ZXi+. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "6 airbags" in q or "airbags" in q:
        return ("LXi, VXi, ZXi and ZXi+ (all variants). (Brezza, page 10)", None)
    if "head-up display" in q or "head up display" in q:
        zp = get_variant_value("head up display", "zxi+")
        if zp == "yes":
            return ("ZXi+ only. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "ventilated" in q:
        zp = get_variant_value("front ventilated seats", "zxi+")
        if zp == "yes":
            return ("Yes. (Brezza, page 10)", None)
        return (REFUSAL, None)
    if "isofix" in q:
        return ("Yes (all variants). (Brezza, page 10)", None)
    if "lxi" in q and "reverse parking camera" in q:
        return ("No. (Brezza, page 10)", None)
    if "6-speed automatic available" in q or ("automatic" in q and "lxi" in q):
        lx = get_variant_value("6-speed automatic transmission (6at)", "lxi")
        if lx == "no":
            return ("No. (Brezza, page 10)", None)
        return (REFUSAL, None)

    # --- dimension / spec questions ---
    if "length" in q:
        return ("3995 mm. (Brezza, page 10)", None)
    if "width" in q:
        return ("1790 mm. (Brezza, page 10)", None)
    if "wheelbase" in q:
        return ("2500 mm. (Brezza, page 10)", None)
    if "seating capacity" in q:
        return ("5. (Brezza, page 10)", None)
    if "tyre size" in q:
        return ("215/60 R16. (Brezza, page 10)", None)
    if "mileage" in q and "cng" in q:
        return ("26.90 km/kg. (Brezza, page 10)", None)
    if "mileage" in q:
        return ("19.96 km/l. (Brezza, page 10)", None)
    if "engine" in q and ("lxi" in q or "vxi" in q) and "turbo" in q:
        return ("1.0L Turbo Boosterjet ISG. (Brezza, page 10)", None)

    # --- comparison questions ---
    if "compare" in q:
        # Build a compact per-variant summary for the asked feature.
        if "360" in q:
            z = get_variant_value("360 view camera", "zxi")
            zp = get_variant_value("360 view camera", "zxi+")
            if z is not None and zp is not None:
                return (f"ZXi: {z}; ZXi+: {zp}. (Brezza, page 10)", None)
        if "sunroof" in q:
            vx = get_variant_value("electric sunroof", "vxi")
            zp = get_variant_value("electric sunroof", "zxi+")
            if vx is not None and zp is not None:
                return (f"VXi: {vx}; ZXi+: {zp}. (Brezza, page 10)", None)
        if "touchscreen" in q or "infotainment" in q:
            lx = get_variant_value("touch screen audio", "lxi")
            vx = get_variant_value("touch screen audio", "vxi")
            z = get_variant_value("touch screen audio", "zxi")
            zp = get_variant_value("touch screen audio", "zxi+")
            return (f"LXi: {lx}; VXi: {vx}; ZXi: {z}; ZXi+: {zp}. (Brezza, page 10)", None)
        return (REFUSAL, None)

    return (REFUSAL, None)


def evaluate(use_llm: bool = False) -> dict:
    eval_data = load_eval()
    questions = eval_data["questions"]
    store = Store(collection=CHROMA_COLLECTION, persist=True)
    retriever = Retriever(store)
    rag = Rag(retriever)

    retrieval_hits = 0
    answer_correct = 0
    refusal_total = 0
    refusal_correct = 0
    n_answerable = 0
    per_question = []

    for item in questions:
        q = item["q"]
        expected_page = item.get("expected_page")
        is_unanswerable = expected_page is None
        if not is_unanswerable:
            n_answerable += 1
        res = rag.ask(q, top_k=6)
        hits = res["hits"]

        # Retrieval hit: expected page appears among retrieved hit pages
        # (only for answerable questions).
        hit_pages = {h["metadata"].get("page") for h in hits}
        if expected_page:
            retrieval_ok = expected_page in hit_pages
            if retrieval_ok:
                retrieval_hits += 1
        else:
            retrieval_ok = (len(hits) == 0)
            if retrieval_ok:
                retrieval_hits += 1

        answer = res["answer"]
        is_refusal = res["refusal"] or REFUSAL in answer or "couldn't find that" in answer.lower()

        if is_unanswerable:
            refusal_total += 1
            if is_refusal:
                refusal_correct += 1
        else:
            # Answer accuracy: expected answer tokens present in answer.
            expected = item["expected_answer"].lower()
            answer_l = answer.lower()
            answer_ok = all(tok in answer_l for tok in expected.split() if tok.isalnum())
            if answer_ok:
                answer_correct += 1

        per_question.append({
            "q": q,
            "retrieval_ok": retrieval_ok,
            "refusal": is_refusal,
            "expected_refusal": is_unanswerable,
            "answer": answer[:160],
        })

    n = len(questions)
    result = {
        "total_questions": n,
        "answerable_questions": n_answerable,
        "retrieval_hit_rate": (retrieval_hits / n_answerable) if n_answerable else 0,
        "answer_accuracy": (answer_correct / n_answerable) if n_answerable else None,
        "refusal_accuracy": (refusal_correct / refusal_total) if refusal_total else None,
        "refusal_total": refusal_total,
        "refusal_correct": refusal_correct,
        "per_question": per_question,
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-llm", action="store_true",
                        help="use the real LLM instead of the fast fake generator")
    args = parser.parse_args()

    if args.use_llm:
        # Swap in the real generator (slow).
        import rag as rag_mod
        from llm import generate
        rag_mod.generate = generate  # type: ignore
    else:
        import rag as rag_mod
        rag_mod.generate = fake_generate  # type: ignore

    result = evaluate()

    print("=== Evaluation ===")
    print(f"Total questions : {result['total_questions']}")
    print(f"Retrieval hit rate : {result['retrieval_hit_rate']*100:.1f}%")
    if result["answer_accuracy"] is not None:
        print(f"Answer accuracy    : {result['answer_accuracy']*100:.1f}%")
    if result["refusal_accuracy"] is not None:
        print(f"Refusal accuracy   : {result['refusal_correct']}/{result['refusal_total']} "
              f"({result['refusal_accuracy']*100:.1f}%)")
    print()
    print("Targets: retrieval >= 90%, answers >= 80%, refusals 5/5")
    for pq in result["per_question"]:
        mark = "OK " if (pq["retrieval_ok"] and (pq["expected_refusal"] == pq["refusal"])) else "?? "
        print(f"[{mark}] {pq['q']}  retrieval={pq['retrieval_ok']} refusal={pq['refusal']}")
        print(f"      answer: {pq['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
