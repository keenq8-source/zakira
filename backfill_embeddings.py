"""Embed every fact that has no vector yet — one pass, resumable.

Usage:
  python backfill_embeddings.py [--db PATH] [--limit N]

Never calls an LLM: it only asks the local Ollama daemon for embeddings.
Safe to re-run: rows already embedded are skipped.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

try:
    from .store import Store
except Exception:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from store import Store  # type: ignore

try:
    from . import embed
except Exception:  # run as a script
    import embed  # type: ignore

MAX_CHARS = 6000  # guard: bge-m3 context is 8192 tokens


def default_db() -> Path:
    home = os.environ.get("HERMES_HOME") or str(Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "hermes")
    return Path(home) / "zakira" / "zakira.db"


def backfill(db_path: str | Path, *, limit: int = 0) -> dict:
    store = Store(db_path)
    store.init()
    if not embed.is_up():
        return {"error": "ollama is not running", "done": 0}
    if not embed.has_model():
        return {"error": f"{embed.EMBED_MODEL} is not pulled", "done": 0}
    rows = store.needs_embedding(limit=limit or 100000)
    done = 0
    t0 = time.time()
    for row in rows:
        vec = embed.embed((row["text"] or "")[:MAX_CHARS])
        if vec:
            store.set_embedding(row["id"], vec)
            store.set_meta("embed_model", embed.EMBED_MODEL)
            store.set_meta("embed_dim", str(len(vec)))
            done += 1
    return {
        "candidates": len(rows),
        "done": done,
        "seconds": round(time.time() - t0, 1),
        "db": str(db_path),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backfill Zakira embeddings from local Ollama.")
    ap.add_argument("--db", default=str(default_db()))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    print(backfill(args.db, limit=args.limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
