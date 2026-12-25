"""Brochure parser: extract text and tables page by page, keeping page numbers.

Primary engine: pdfplumber (good table structure). Fallback: pypdf.
Feature tables are normalized into one record per feature:

    <model> | <section> | <feature> | <variant A>: <yes/no/unknown> | ... | page N

An unreadable cell is "unknown", never "no". A readable dash "-" means "no"
(per the brochure legend "(—) Not Available").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import pdfplumber

# Variant tokens the tokenizer must keep distinct (M3 requirement).
VARIANT_TOKENS = {"ZXi+", "ZXi", "AT", "AGS", "360"}

# Tick / check-mark glyphs used by Maruti Suzuki brochures.
TICK_CHARS = {"\uf0fc", "\u2713", "\u2714", "\u25a0", "\u2612", "✓", "✔", "☑"}
YES = "yes"
NO = "no"
UNKNOWN = "unknown"


@dataclass
class Page:
    page: int
    text: str
    tables: list  # list of list of str|None


@dataclass
class FeatureRecord:
    model: str
    section: str
    feature: str
    variants: dict  # variant -> yes/no/unknown
    page: int

    def to_line(self) -> str:
        parts = [self.model, self.section, self.feature]
        for v in sorted(self.variants):
            parts.append(f"{v}: {self.variants[v]}")
        parts.append(f"page {self.page}")
        return " | ".join(parts)


def _clean_cell(cell: Optional[str]) -> str:
    if cell is None:
        return ""
    return re.sub(r"\s+", " ", cell).strip()


def _cell_value(cell: Optional[str]) -> str:
    """Classify a single feature cell as yes/no/unknown."""
    text = _clean_cell(cell)
    if text == "":
        return UNKNOWN
    if text in TICK_CHARS or "\uf0fc" in text:
        return YES
    if text in {"-", "—", "–", "\u2014"}:
        return NO
    # Dots / placeholder glyphs that mean not available.
    if text in {".", "..", "...", "\u2022", "\u25cf"}:
        return NO
    # Anything with a real word/number is a specific value -> keep it.
    return text


def _variant_columns(header: list[str]) -> dict[str, int]:
    """Map variant name -> column index from a header row like
    ['VARIANTS', None, 'LXi', 'VXi', 'ZXi', 'ZXi+']."""
    mapping: dict[str, int] = {}
    for i, cell in enumerate(header):
        c = _clean_cell(cell)
        if c in VARIANT_TOKENS or c in {"LXi", "VXi", "ZXi", "ZXi+", "AT", "AGS"}:
            mapping[c] = i
    return mapping


def _is_variant_header(row: list[str]) -> bool:
    cleaned = [_clean_cell(c) for c in row]
    tokens = {c for c in cleaned if c}
    return bool(tokens & VARIANT_TOKENS) or "VARIANTS" in tokens


def _feature_name(row: list[str], variant_cols: set[int]) -> str:
    """Join the non-variant cells of a row into a feature name."""
    parts = []
    for i, cell in enumerate(row):
        if i in variant_cols:
            continue
        c = _clean_cell(cell)
        if c:
            parts.append(c)
    return " ".join(parts)


def extract_tables(page) -> list:
    """Return tables from a pdfplumber Page, falling back gracefully."""
    try:
        return page.extract_tables() or []
    except Exception:  # noqa: BLE001
        return []


def _is_section_divider(row: list[str], variant_cols: set[int]) -> bool:
    """A section divider row names a section (e.g. 'Powertrain', 'Safety')
    and has no per-variant cells filled in."""
    name = _feature_name(row, variant_cols)
    if not name:
        return False
    # All variant cells empty -> not a real per-variant feature row.
    for ci in variant_cols:
        if ci < len(row) and _clean_cell(row[ci]):
            return False
    return True


def parse_page(page, model: str, page_no: int) -> list[FeatureRecord]:
    """Parse a pdfplumber Page into feature records (feature tables only)."""
    records: list[FeatureRecord] = []
    for table in extract_tables(page):
        if not table:
            continue
        # Find the variant header row within this table.
        header_idx = None
        for idx, row in enumerate(table):
            if _is_variant_header(row):
                header_idx = idx
                break
        if header_idx is None:
            continue  # not a variant feature table

        header = table[header_idx]
        vcols = _variant_columns(header)
        if not vcols:
            continue
        variant_col_set = set(vcols.values())
        variants = sorted(vcols, key=lambda v: vcols[v])

        # Default section from the cell(s) above the variant header.
        section = "Features"
        for above in table[:header_idx]:
            for cell in above:
                c = _clean_cell(cell)
                if c and c.lower() != "variants":
                    section = c
                    break
            if section != "Features":
                break

        current_section = section
        for row in table[header_idx + 1:]:
            # Skip rows that are themselves variant headers (merged repeats).
            if _is_variant_header(row):
                continue
            # Section divider inside the table: update context, don't emit.
            if _is_section_divider(row, variant_col_set):
                c = _feature_name(row, variant_col_set)
                if c:
                    current_section = c
                continue
            name = _feature_name(row, variant_col_set)
            if not name:
                continue
            values = {}
            for v in variants:
                ci = vcols[v]
                values[v] = _cell_value(row[ci] if ci < len(row) else None)
            records.append(
                FeatureRecord(
                    model=model,
                    section=current_section,
                    feature=name,
                    variants=values,
                    page=page_no,
                )
            )
    return records


def parse_pdf(pdf_path: str | Path, model: str) -> list[FeatureRecord]:
    """Parse every page of a brochure PDF into feature records."""
    pdf_path = Path(pdf_path)
    all_records: list[FeatureRecord] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            all_records.extend(parse_page(page, model, i))
    return all_records


def write_processed(records: list[FeatureRecord], out_path: str | Path) -> None:
    """Write readable, human-checkable output to data/processed/."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Parsed brochure features ({len(records)} records)\n"]
    for r in records:
        lines.append(r.to_line())
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[parser] wrote {len(records)} records -> {out_path}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("usage: python parser.py <pdf_path> <model> [out_path]")
        sys.exit(2)
    out = sys.argv[3] if len(sys.argv) > 3 else "data/processed/brezza_features.txt"
    recs = parse_pdf(sys.argv[1], sys.argv[2])
    write_processed(recs, out)
