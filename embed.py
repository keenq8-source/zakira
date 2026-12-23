"""Zakira embeddings — the ONLY module that talks HTTP, and only to loopback Ollama.

No API keys, no cloud. If Ollama is down every function returns None / False
and the caller falls back to FTS5.
"""

from __future__ import annotations

import json
import urllib.request

OLLAMA_BASE = "http://127.0.0.1:11434"
EMBED_MODEL = "bge-m3"


def _get_json(url: str, timeout: float = 1.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


def _post_json(url: str, payload: dict, timeout: float = 20.0) -> dict | None:
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return None


def is_up(base: str = OLLAMA_BASE) -> bool:
    """True when the local Ollama daemon answers. Never raises."""
    data = _get_json(base.rstrip("/") + "/api/tags", timeout=1.0)
    return bool(data and isinstance(data.get("models"), list))


def has_model(model: str = EMBED_MODEL, base: str = OLLAMA_BASE) -> bool:
    data = _get_json(base.rstrip("/") + "/api/tags", timeout=1.0)
    if not data:
        return False
    names = [m.get("name", "") for m in data.get("models", []) or []]
    return any(n == model or n.startswith(model + ":") for n in names)


def embed(text: str, *, model: str = EMBED_MODEL, base: str = OLLAMA_BASE) -> list[float] | None:
    """One embedding vector for ``text``; None when Ollama is unavailable."""
    text = (text or "").strip()
    if not text:
        return None
    data = _post_json(
        base.rstrip("/") + "/api/embed",
        {"model": model, "input": text},
        timeout=20.0,
    )
    if not data:
        return None
    vecs = data.get("embeddings")
    if isinstance(vecs, list) and vecs and isinstance(vecs[0], list):
        return [float(x) for x in vecs[0]]
    vec = data.get("embedding")  # legacy /api/embeddings shape
    if isinstance(vec, list):
        return [float(x) for x in vec]
    return None
