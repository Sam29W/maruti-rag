"""Retrieval: vector + BM25 merged with Reciprocal Rank Fusion (RRF).

Model filtering: if the question names a model, filter to it. If comparing,
retrieve per model.
"""

from __future__ import annotations

from typing import Optional

from config import RRF_K, TOP_K
from store import Store


def _named_models(text: str, known: list[str]) -> list[str]:
    """Return known model names mentioned in the text (whole-word match)."""
    import re

    found = []
    low = text.lower()
    for m in known:
        # Word-boundary match; escape regex specials.
        pattern = r"(?<!\w)" + re.escape(m.lower()) + r"(?!\w)"
        if re.search(pattern, low):
            found.append(m)
    return found


class Retriever:
    def __init__(self, store: Store):
        self.store = store

    def retrieve(
        self, query: str, model: Optional[str] = None, top_k: int = TOP_K
    ) -> list[dict]:
        """Retrieve top_k chunks for query.

        If `model` is given, filter results to that model. RRF merges vector
        and BM25 rankings.
        """
        vector_hits = self.store.query(query, top_k=top_k * 4)
        bm25_hits = self.store.bm25_query(query, top_k=top_k * 4)
        merged = self._rrf(vector_hits, bm25_hits)

        # Model filter (applied after retrieval so ranking stays fair).
        if model:
            merged = [h for h in merged if h["metadata"].get("model") == model]

        # Attach real metadata to BM25 hits that lack it.
        ids_to_fetch = [h.get("_id") for h in merged if h.get("_id") and not h["metadata"].get("model")]
        if ids_to_fetch:
            meta_map = self.store.get_metadata_for_ids(ids_to_fetch)
            for h in merged:
                if h.get("_id") and h["metadata"] and not h["metadata"].get("model"):
                    h["metadata"].update(meta_map.get(h["_id"], {}))

        # Stable sort by score desc.
        merged.sort(key=lambda h: h.get("score", 0), reverse=True)
        return merged[:top_k]

    def retrieve_for_models(
        self, query: str, models: list[str], top_k_per_model: int = TOP_K
    ) -> dict[str, list[dict]]:
        """Retrieve per model (for comparison questions)."""
        out: dict[str, list[dict]] = {}
        for m in models:
            out[m] = self.retrieve(query, model=m, top_k=top_k_per_model)
        return out

    # ------------------------------------------------------------------ RRF
    def _rrf(self, vector_hits: list[dict], bm25_hits: list[dict]) -> list[dict]:
        """Reciprocal Rank Fusion: score = 1 / (k + rank)."""
        ranks: dict[str, list[tuple[int, dict]]] = {}
        # Use document text as the identity key.
        def key_of(h: dict) -> str:
            return h["text"]

        for rank, h in enumerate(vector_hits, start=1):
            ranks.setdefault(key_of(h), []).append(("vector", rank, h))
        for rank, h in enumerate(bm25_hits, start=1):
            ranks.setdefault(key_of(h), []).append(("bm25", rank, h))

        fused: dict[str, dict] = {}
        for doc_key, entries in ranks.items():
            score = sum(1.0 / (RRF_K + rank) for _source, rank, _h in entries)
            # Prefer the vector hit's metadata (it has real metadata).
            base = next((h for _s, _r, h in entries if _s == "vector"), entries[0][2])
            fused[doc_key] = {
                "text": base["text"],
                "metadata": dict(base.get("metadata", {})),
                "score": score,
                "source": "rrf",
            }
        return list(fused.values())

    # ------------------------------------------------------------------ models
    def known_models(self) -> list[str]:
        """Distinct models in the store."""
        try:
            res = self.store.collection.get(include=["metadatas"])
            models = set()
            for meta in res.get("metadatas", []):
                if meta and meta.get("model"):
                    models.add(meta["model"])
            return sorted(models)
        except Exception:  # noqa: BLE001
            return []
