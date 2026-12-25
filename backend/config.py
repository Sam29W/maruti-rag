"""Configuration for the Maruti Suzuki Brochure RAG app.

All settings come from environment variables (loaded from .env when present)
with safe defaults. Nothing here reads PDFs or talks to the network.
"""

import os
from pathlib import Path

# Resolve the project root (this file lives in backend/).
ROOT = Path(__file__).resolve().parents[1]

def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)

def env_bool(key: str, default: bool = False) -> bool:
    return env(key, str(default)).lower() in {"1", "true", "yes", "on"}

def env_int(key: str, default: int) -> int:
    try:
        return int(env(key, str(default)))
    except ValueError:
        return default

def env_float(key: str, default: float) -> float:
    try:
        return float(env(key, str(default)))
    except ValueError:
        return default

def env_list(key: str, default=None):
    raw = env(key, "")
    if not raw:
        return default if default is not None else []
    return [item.strip() for item in raw.split(",") if item.strip()]

# --- Project paths ---
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SOURCES_FILE = DATA_DIR / "sources.json"
EVAL_FILE = DATA_DIR / "eval.json"

CHROMA_PERSIST_DIR = ROOT / env("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION = env("CHROMA_COLLECTION", "maruti_brochures")

# --- LLM ---
OLLAMA_BASE_URL = env("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = env("OLLAMA_MODEL", "qwen3.5:4b")
LLM_TIMEOUT = env_int("LLM_TIMEOUT", 180)

LLM_BASE_URL = env("LLM_BASE_URL", "")
LLM_API_KEY = env("LLM_API_KEY", "")
LLM_MODEL = env("LLM_MODEL", "")

# --- Retrieval ---
CHUNK_SIZE = env_int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = env_int("CHUNK_OVERLAP", 150)
TOP_K = env_int("TOP_K", 6)
RRF_K = env_int("RRF_K", 60)

# --- API / security ---
CORS_ORIGINS = env_list("CORS_ORIGINS", [])
ASK_RATE_LIMIT = env_int("ASK_RATE_LIMIT", 30)
MAX_QUESTION_LENGTH = env_int("MAX_QUESTION_LENGTH", 500)

# --- Embedding model (fastembed, CPU) ---
EMBEDDING_MODEL = env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
