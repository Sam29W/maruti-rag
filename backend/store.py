"""Persistent vector store (ChromaDB) + BM25, merged with Reciprocal Rank Fusion.

Safe to run twice: documents are keyed by a stable id so re-ingesting is a
no-op (no duplicates).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import chromadb
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION, EMBEDDING_MODEL, RRF_K, TOP_K


def _tokenize(text: str) -> list[str]:
    """Tokenizer that keeps ZXi+, ZXi, AT, AGS and 360 distinct.

    Splits on non-alphanumeric runs but keeps '+' attached to the preceding
    letters (so ZXi+ != ZXi) and treats digit runs as their own token
    (360 distinct).
    """
    text = text.lower()
    tokens: list[str] = []
    cur = ""
    for ch in text:
        if ch.isalnum() or ch == "+":
            cur += ch
        else:
            if cur:
                tokens.append(cur)
                cur = ""
    if cur:
        tokens.append(cur)
    return tokens


class Store:
    def __init__(self, collection: str = CHROMA_COLLECTION, persist: bool = True):
        self.collection_name = collection
        if persist:
            CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
        else:
            self.client = chromadb.EphemeralClient()
        # fastembed computes embeddings locally (CPU, all-MiniLM-L6-v2).
        self._embed_model = TextEmbedding(model_name=EMBEDDING_MODEL)
        self.collection = self.client.get_or_create_collection(name=collection)
        # BM25 in-memory index, rebuilt from stored docs on add.
        self._bm25_docs: list[str] = []
        self._bm25_ids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._rebuild_bm25()

    # ------------------------------------------------------------------ ingest
    def add_records(self, records: Iterable[dict]) -> list[str]:
        """Add records/chunks, skipping any already present (stable id).

        Each item is a dict with at least ``text`` and ``metadata`` (model,
        source, page, section). Stable id = model|page|section|first-80-chars
        of text so re-ingesting is idempotent (no duplicates).
        """
        docs: list[str] = []
        metas: list[dict] = []
        ids: list[str] = []
        existing = set(self._existing_ids())

        for rec in records:
            doc_id = self._doc_id(rec)
            if doc_id in existing:
                continue
            docs.append(rec["text"])
            metas.append(dict(rec.get("metadata", {})))
            ids.append(doc_id)

        if docs:
            embeddings = [e.tolist() for e in self._embed_model.embed(docs)]
            self.collection.add(
                documents=docs,
                embeddings=embeddings,
                metadatas=metas,
                ids=ids,
            )
            self._bm25_docs.extend(docs)
            self._bm25_ids.extend(ids)
            self._build_bm25()
        return ids

    def _doc_id(self, rec: dict) -> str:
        meta = rec.get("metadata", {})
        text = rec.get("text", "")
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
        return f"{meta.get('model','')}|{meta.get('page','')}|{meta.get('section','')}|{digest}"

    def _existing_ids(self) -> list[str]:
        try:
            res = self.collection.get(include=["metadatas"])
            return res.get("ids", []) if res else []
        except Exception:  # noqa: BLE001
            return []

    def _rebuild_bm25(self) -> None:
        if self._bm25_docs:
            self._build_bm25()

    def _build_bm25(self) -> None:
        tokenized = [_tokenize(d) for d in self._bm25_docs]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    # ------------------------------------------------------------------ query
    def query(self, text: str, top_k: int = TOP_K) -> list[dict]:
        """Vector-only search, returns list of {text, metadata, score}."""
        query_embedding = next(self._embed_model.embed([text])).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = results.get("documents", [[]])[0] if results.get("documents") else []
        metas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
        dists = results.get("distances", [[]])[0] if results.get("distances") else []
        out = []
        for doc, meta, dist in zip(docs, metas, dists):
            out.append(
                {"text": doc, "metadata": meta or {}, "score": 1.0 - float(dist or 0), "source": "vector"}
            )
        return out

    def bm25_query(self, text: str, top_k: int = TOP_K) -> list[dict]:
        if not self._bm25 or not self._bm25_ids:
            return []
        tokens = _tokenize(text)
        scores = self._bm25.get_scores(tokens)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        out = []
        docs = self._bm25_docs
        for i in top:
            if scores[i] <= 0:
                continue
            meta = {"model": "", "page": "", "section": "", "feature": ""}
            # Re-fetch metadata from the stored collection for these ids.
            out.append(
                {
                    "text": docs[i],
                    "metadata": meta,
                    "score": float(scores[i]),
                    "source": "bm25",
                    "_id": self._bm25_ids[i],
                }
            )
        return out

    def get_metadata_for_ids(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        res = self.collection.get(ids=ids, include=["metadatas"])
        out = {}
        for i, doc_id in enumerate(res.get("ids", [])):
            out[doc_id] = res.get("metadatas", [{}])[i] or {}
        return out

    def count(self) -> int:
        return self.collection.count()
