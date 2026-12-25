"""Terminal chat: python scripts/ask.py

Loads the persisted Chroma store, rebuilds the BM25 index, and answers
questions from the indexed brochures.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from store import Store  # noqa: E402
from retriever import Retriever  # noqa: E402
from rag import Rag  # noqa: E402
from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION  # noqa: E402


def main() -> int:
    store = Store(collection=CHROMA_COLLECTION, persist=True)
    print(f"[ask] loaded store: {store.count()} documents")
    if store.count() == 0:
        print("[ask] WARNING: store is empty. Run scripts/ingest.py first.")
    retriever = Retriever(store)
    rag = Rag(retriever)
    print("[ask] ready. Type your question, or Ctrl-C to exit.")
    print("      (Models indexed:", ", ".join(retriever.known_models()) or "none", ")")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[ask] goodbye")
            return 0
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("[ask] goodbye")
            return 0
        res = rag.ask(q)
        print("\n" + res["answer"])
        if res["hits"]:
            print("\n--- sources ---")
            seen = set()
            for h in res["hits"]:
                m = h["metadata"]
                key = (m.get("model"), m.get("page"))
                if key in seen:
                    continue
                seen.add(key)
                print(f"  {m.get('model')} | page {m.get('page')} | {m.get('section')}")
        if res.get("error"):
            print(f"\n[note] {res['error']}")


if __name__ == "__main__":
    raise SystemExit(main())
