"""Import Mnemosyne vault entries (markdown) as Zakira facts.

Read-only on the vault. Idempotent: a second run adds 0 facts.

Usage (Hermes venv python):
  python migrate_mnemosyne.py --vault ~/hermes-memory-vault \\
                              --db $HERMES_HOME/zakira/zakira.db [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

try:
    from .store import Store
except Exception:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from store import Store  # type: ignore

FRONT_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.S)


def parse_entry(path: Path) -> tuple[dict, str]:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    fm: dict = {}
    body = raw
    m = FRONT_RE.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fm[k.strip()] = v.strip()
        body = raw[m.end():]
    lines = body.strip().splitlines()
    if lines and lines[0].lstrip().startswith("# "):
        lines = lines[1:]
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return fm, text


def iter_vault(vault: Path):
    for p in sorted(Path(vault).rglob("*.md")):
        yield p


def migrate(vault: str | Path, db_path: str | Path, *, dry_run: bool = False) -> dict:
    vault = Path(vault)
    store = Store(db_path)
    store.init()
    total = added = skipped = empty = 0
    for path in iter_vault(vault):
        total += 1
        fm, text = parse_entry(path)
        if not text:
            empty += 1
            continue
        if store.find_by_text(text) is not None:
            skipped += 1
            continue
        if not dry_run:
            store.add(
                text,
                kind="told",
                trust=0.7,
                source="mnemosyne:" + str(path.relative_to(vault)).replace("\\", "/"),
                source_date=(fm.get("date") or "")[:10] or None,
            )
        added += 1
    return {"total": total, "added": added, "skipped": skipped, "empty": empty, "db": str(db_path)}


def default_db() -> Path:
    home = os.environ.get("HERMES_HOME") or str(Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "hermes")
    return Path(home) / "zakira" / "zakira.db"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate a Mnemosyne vault into a Zakira database.")
    ap.add_argument("--vault", default=str(Path.home() / "hermes-memory-vault"))
    ap.add_argument("--db", default=str(default_db()))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    result = migrate(args.vault, args.db, dry_run=args.dry_run)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
