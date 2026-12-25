"""Download official Maruti Suzuki brochure PDFs into data/raw/.

Usage (PowerShell):
    .venv\Scripts\python.exe scripts\download.py

Reads model -> URL mapping from data/sources.json and downloads any missing
PDFs. Never commits PDFs (data/raw/ is git-ignored).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SOURCES_FILE = DATA_DIR / "sources.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36",
}


def load_sources() -> dict:
    if not SOURCES_FILE.exists():
        print(f"[download] {SOURCES_FILE} not found; creating empty.")
        return {}
    return json.loads(SOURCES_FILE.read_text(encoding="utf-8"))


def save_sources(sources: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SOURCES_FILE.write_text(
        json.dumps(sources, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def download(url: str, dest: Path) -> bool:
    try:
        with requests.get(url, headers=HEADERS, timeout=60, stream=True) as r:
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        print(f"[download] OK {dest.name} ({dest.stat().st_size} bytes)")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[download] FAIL {url} -> {exc}")
        return False


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = load_sources()
    if not sources:
        # Seed with the official Brezza brochures discovered on marutisuzuki.com.
        sources = {
            "Brezza": {
                "url": "https://www.marutisuzuki.com/content/dam/msil/arena/in/en/assets/cars/brezza/brochures/new_brezza_brochure.pdf",
                "alternate": "https://www.marutisuzuki.com/content/dam/msil/arena/in/en/assets/cars/brezza/brochures/Brezza%20Brochure.pdf",
                "model": "Brezza",
                "source": "marutisuzuki.com (Arena)",
            }
        }
        save_sources(sources)

    ok = True
    for model, info in sources.items():
        url = info.get("url")
        alt = info.get("alternate")
        dest = RAW_DIR / f"{model.lower()}.pdf"
        if dest.exists():
            print(f"[download] skip {dest.name} already exists")
            continue
        if not url:
            print(f"[download] no URL for {model}; skipping")
            ok = False
            continue
        if not download(url, dest) and alt:
            print(f"[download] trying alternate for {model}")
            download(alt, dest)
        # record download date
        from datetime import date, timezone

        info["downloaded"] = date.today().isoformat()
        save_sources(sources)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
