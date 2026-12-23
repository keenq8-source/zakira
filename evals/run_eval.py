"""Recall eval for Zakira.

Builds a throwaway database from ``queries.json`` (generic seed facts — no personal data), asks
every question, and reports recall@5 for two modes:

  fts     FTS5 prefix matching only
  hybrid  FTS5 + local Ollama embeddings (bge-m3)

Usage:
  python evals/run_eval.py            # both modes (hybrid skipped if Ollama/bge-m3 absent)
  python evals/run_eval.py --mode fts
  python evals/run_eval.py --verbose  # print the misses
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # plugin root (plugin.yaml lives here)

# Hermes source (for agent.memory_provider): HERMES_AGENT_SRC or the default install path.
_hermes = os.environ.get("HERMES_AGENT_SRC") or str(
    Path(os.environ.get("LOCALAPPDATA", "")) / "hermes" / "hermes-agent"
)
if _hermes not in sys.path:
    sys.path.insert(0, _hermes)


def _load_package():
    spec = importlib.util.spec_from_file_location(
        "zakira", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zakira"] = mod
    spec.loader.exec_module(mod)
    return mod


def run_mode(mode: str, data: dict, limit: int = 5, verbose: bool = False) -> dict:
    zakira = _load_package()
    with tempfile.TemporaryDirectory() as tmp:
        provider = zakira.ZakiraProvider(config={"max_prefetch_results": limit})
        provider.initialize("eval", hermes_home=tmp)

        if mode == "fts":  # freeze the Ollama probe off before any add embeds a fact
            provider._ollama_checked_at = time.time() + 3600
            provider._ollama_up = False

        idmap: dict[str, int] = {}
        for row in data["seed"]:
            res = json.loads(
                provider.handle_tool_call(
                    "zakira_memory", {"action": "add", "text": row["text"], "kind": "told"}
                )
            )
            idmap[row["id"]] = int(res["id"])

        if mode == "hybrid":
            provider._embed_pending(limit=200)
            embedded = provider._store.stats()["embedded"]
            if embedded < len(data["seed"]):
                return {"mode": mode, "skipped": f"ollama/bge-m3 unavailable (embedded {embedded}/{len(data['seed'])})"}

        hits = 0
        latencies: list[float] = []
        misses: list[dict] = []
        for q in data["queries"]:
            expect = {idmap[str(e)] for e in q["expect"]}
            t0 = time.time()
            rows = provider._recall(q["q"], limit=limit)
            latencies.append(time.time() - t0)
            got = {r["id"] for r in rows}
            if expect & got:
                hits += 1
            else:
                misses.append({"q": q["q"], "expected": q["expect"], "got": [r["id"] for r in rows]})
        provider.shutdown()

    out = {
        "mode": mode,
        "queries": len(data["queries"]),
        "recall_at": limit,
        "hits": hits,
        "score": round(hits / max(1, len(data["queries"])) * 100),
        "mean_ms": round(sum(latencies) / max(1, len(latencies)) * 1000, 1),
        "misses": misses,
    }
    if verbose:
        for m in misses:
            print("  MISS:", m["q"], "expected", m["expected"], "got", m["got"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zakira recall eval")
    ap.add_argument("--mode", choices=["fts", "hybrid", "both"], default="both")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    data = json.loads((HERE / "queries.json").read_text(encoding="utf-8"))
    modes = ["fts", "hybrid"] if args.mode == "both" else [args.mode]
    results = []
    for mode in modes:
        r = run_mode(mode, data, limit=args.limit, verbose=args.verbose)
        results.append(r)
        if "skipped" in r:
            print(f"{mode:>7}: skipped — {r['skipped']}")
        else:
            print(
                f"{mode:>7}: recall@{args.limit} {r['hits']}/{r['queries']} = {r['score']}%  "
                f"· mean {r['mean_ms']} ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
