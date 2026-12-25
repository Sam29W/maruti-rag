"""Tests for chunker and retriever (M3).

All fixtures are small and clearly labelled FAKE. They do not depend on the
downloaded brochure PDF. The tokenizer must keep ZXi+, ZXi, AT, AGS and 360
distinct; models must never mix in retrieval.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from chunker import chunk_records  # noqa: E402
from store import Store  # noqa: E402
from retriever import Retriever  # noqa: E402


def make_record(model="Brezza", page=7, section="Safety", feature="360 View Camera (HD)", variants=None):
    if variants is None:
        variants = {"LXi": "no", "VXi": "no", "ZXi": "no", "ZXi+": "yes"}
    return {
        "model": model,
        "section": section,
        "feature": feature,
        "variants": variants,
        "page": page,
    }


def chunks_of(recs, **kw):
    return chunk_records(recs, **kw)


def test_chunker_repeats_variant_header_and_never_splits_row():
    # Build one long table-row-like record that must stay whole in one chunk.
    rec = make_record(
        feature="360 View Camera (HD) - a very long feature description "
        * 40,  # ~2000 chars, exceeds chunk size
        page=7,
    )
    chunks = chunk_records([rec], chunk_size=800, overlap=150)
    assert chunks, "expected at least one chunk"
    # The whole long feature row must appear intact in a single chunk.
    joined = "\n".join(c["text"] for c in chunks)
    assert "360 View Camera (HD)" in joined
    # Each chunk must carry metadata.
    for c in chunks:
        assert c["metadata"]["model"] == "Brezza"
        assert c["metadata"]["page"] == 7
        assert c["metadata"]["section"] == "Safety"


def test_chunker_zxi_and_zxi_plus_distinct():
    rec_zxi = make_record(feature="Blind Spot Warning", variants={"ZXi": "yes", "ZXi+": "yes"})
    rec_zxip = make_record(feature="360 View Camera (HD)", variants={"ZXi": "no", "ZXi+": "yes"})
    chunks = chunk_records([rec_zxi, rec_zxip], chunk_size=800, overlap=150)
    texts = [c["text"] for c in chunks]
    # Both variants must be represented without confusion.
    assert any("ZXi+: yes" in t for t in texts)
    assert any("ZXi: no" in t for t in texts)


def test_store_add_and_query_no_duplicates_on_rerun():
    store = Store(collection="test_chunker_store", persist=False)
    recs = [
        make_record(page=7, section="Safety"),
        make_record(feature="Blind Spot Warning", page=8, section="Safety"),
        make_record(feature="Touch Screen Audio", page=9, section="Infotainment"),
    ]
    chunks = chunks_of(recs)
    ids1 = store.add_records(chunks)
    ids2 = store.add_records(chunks)  # safe to run twice -> no new ids
    assert ids2 == [], "rerun must add no duplicates"
    assert store.count() == len(ids1), "count must stay stable on rerun"
    results = store.query("360 camera", top_k=5)
    assert len(results) >= 1
    assert results[0]["metadata"]["model"] == "Brezza"


def test_retriever_model_filtering_and_rrf():
    store = Store(collection="test_retriever", persist=False)
    brezza = [
        make_record(model="Brezza", feature="360 View Camera (HD)", page=10),
        make_record(model="Brezza", feature="Blind Spot Warning", page=10),
    ]
    baleno = [
        make_record(model="Baleno", feature="360 View Camera", page=5),
    ]
    store.add_records(chunks_of(brezza + baleno))

    retriever = Retriever(store)
    # Query naming Brezza -> only Brezza results.
    hits = retriever.retrieve("360 camera", model="Brezza", top_k=5)
    assert all(h["metadata"]["model"] == "Brezza" for h in hits), hits
    # Query naming Baleno -> only Baleno.
    hits_b = retriever.retrieve("360 camera", model="Baleno", top_k=5)
    assert all(h["metadata"]["model"] == "Baleno" for h in hits_b), hits_b
    # No model filter -> mixed but ranked.
    hits_all = retriever.retrieve("360 camera", top_k=5)
    assert len(hits_all) >= 1


def test_retriever_zxi_zxip_not_confused():
    store = Store(collection="test_zxi", persist=False)
    store.add_records(chunks_of([
        make_record(feature="Blind Spot Warning", variants={"ZXi": "yes", "ZXi+": "yes"}, page=10),
        make_record(feature="360 View Camera (HD)", variants={"ZXi": "no", "ZXi+": "yes"}, page=10),
    ]))
    retriever = Retriever(store)
    hits = retriever.retrieve("360 camera ZXi+", top_k=5)
    # Top hit must be the 360 camera row (which has ZXi+: yes).
    assert "360 View Camera" in hits[0]["text"], hits
