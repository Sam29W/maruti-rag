"""Chunking for brochure feature records.

Target ~800 characters per chunk with ~150 overlap, but never split a single
feature row. Every table chunk repeats the variant header so variant columns
always line up. Metadata: model, source, page, section.
"""

from __future__ import annotations

from typing import Iterable

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def _render_record(rec: dict) -> str:
    """Render one feature record as a single line (never split across chunks)."""
    variants = " | ".join(f"{v}: {val}" for v, val in sorted(rec["variants"].items()))
    return (
        f"{rec['model']} | {rec['section']} | {rec['feature']} | "
        f"{variants} | page {rec['page']}"
    )


def _variant_header_line(rec: dict) -> str:
    """Header line repeated at the start of each table chunk."""
    return f"{rec['model']} | {rec['section']} | VARIANTS: " + " | ".join(
        sorted(rec["variants"].keys())
    )


def chunk_records(
    records: Iterable[dict], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[dict]:
    """Chunk feature records without splitting any row.

    Each record is rendered as one indivisible line. Records are packed into
    chunks up to chunk_size characters; when a single record line exceeds
    chunk_size it still goes into its own chunk (never split). Every chunk
    that comes from a table record starts with the variant header line so the
    variant columns stay aligned.

    Returns a list of dicts: {"text": str, "metadata": {...}}.
    """
    chunks: list[dict] = []
    current_text = ""
    current_meta: dict | None = None

    def flush() -> None:
        nonlocal current_text, current_meta
        if current_text.strip() and current_meta is not None:
            chunks.append({"text": current_text.strip(), "metadata": dict(current_meta)})
        current_text = ""
        current_meta = None

    for rec in records:
        line = _render_record(rec)
        header = _variant_header_line(rec)
        # If the line itself doesn't fit with anything else, give it its own chunk.
        if len(line) > chunk_size:
            flush()
            text = header + "\n" + line
            chunks.append(
                {"text": text, "metadata": _meta(rec)}
            )
            continue

        # First record in a new chunk: include header.
        if current_meta is None:
            current_meta = _meta(rec)
            current_text = header + "\n" + line
            continue

        # Same model/section -> can join; different -> flush and start new.
        same = (
            current_meta.get("model") == rec.get("model")
            and current_meta.get("section") == rec.get("section")
        )
        if not same:
            flush()
            current_meta = _meta(rec)
            current_text = header + "\n" + line
            continue

        candidate = current_text + "\n" + line
        if len(candidate) <= chunk_size:
            current_text = candidate
        else:
            flush()
            current_meta = _meta(rec)
            current_text = header + "\n" + line

    flush()
    return chunks


def _meta(rec: dict) -> dict:
    return {
        "model": rec.get("model", ""),
        "source": rec.get("source", ""),
        "page": rec.get("page", 0),
        "section": rec.get("section", ""),
    }
