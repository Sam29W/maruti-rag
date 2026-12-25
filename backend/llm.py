"""LLM client: Ollama by default, or any OpenAI-compatible API.

Reads OLLAMA_BASE_URL / OLLAMA_MODEL (default) or LLM_BASE_URL / LLM_API_KEY /
LLM_MODEL from config. Returns (text, error). On any failure returns
("", err) so the caller can fall back to showing retrieved passages.
"""

from __future__ import annotations

import json
from typing import Optional

import requests

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    LLM_TIMEOUT,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)


def _ollama_chat(model: str, system: str, user: str, timeout: int = LLM_TIMEOUT) -> Optional[str]:
    """Call Ollama /api/chat. Returns text or None on failure."""
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        return data.get("message", {}).get("content")
    except Exception:  # noqa: BLE001
        return None


def _openai_chat(model: str, system: str, user: str, timeout: int) -> Optional[str]:
    """Call an OpenAI-compatible /v1/chat/completions. Returns text or None."""
    if not LLM_BASE_URL:
        return None
    try:
        headers = {"Content-Type": "application/json"}
        if LLM_API_KEY:
            headers["Authorization"] = f"Bearer {LLM_API_KEY}"
        r = requests.post(
            f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
            },
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001
        return None


def generate(
    system: str, user: str, timeout: int = 120
) -> tuple[str, Optional[str]]:
    """Generate an answer.

    Returns (text, error). text is non-empty on success; error is non-empty on
    failure. Exactly one of text/error is non-empty.
    """
    model = LLM_MODEL or OLLAMA_MODEL
    # Prefer OpenAI-compatible API when its base URL is configured.
    if LLM_BASE_URL:
        text = _openai_chat(model, system, user, timeout)
        if text is not None:
            return text, None
        # fall through to Ollama as a fallback
    text = _ollama_chat(model, system, user, timeout)
    if text is not None:
        return text, None
    return "", "LLM not reachable"
