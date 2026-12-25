"""Ingest official brochure PDFs into the ChromaDB + BM25 store.

Safe to run twice: stable chunk ids mean no duplicates.

Usage (PowerShell):
    .venv\Scripts\python.exe scripts\ingest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from parser import parse_pdf  # noqa: E402
from chunker import chunk_records  # noqa: E402
from store import Store  # noqa: E402
from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION  # noqa: E402
import json
from dataclasses import asdict

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
SOURCES_FILE = DATA_DIR / "sources.json"


def main() -> int:
    SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    sources = {}
    if SOURCES_FILE.exists():
        sources = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))

    store = Store(collection=CHROMA_COLLECTION, persist=True)
    total_added = 0
    for model, info in sources.items():
        pdf = RAW_DIR / f"{model.lower()}.pdf"
        if not pdf.exists():
            print(f"[ingest] {model}: no PDF at {pdf}, skipping")
            continue
        print(f"[ingest] {model}: parsing {pdf.name}")
        records = [asdict(r) for r in parse_pdf(pdf, model)]
        print(f"[ingest] {model}: {len(records)} feature records")
        chunks = chunk_records(records)
        ids = store.add_records(chunks)
        total_added += len(ids)
        print(f"[ingest] {model}: {len(ids)} chunks added (store now {store.count()})")

    print(f"[ingest] done. {store.count()} documents in store.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
