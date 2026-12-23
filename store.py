"""Zakira fact store — stdlib SQLite (FTS5) only, no Hermes imports.

Rules the store enforces (see PLAN.md):
- facts are never overwritten: ``supersede`` / ``retire`` set ``valid_to``
- ``text_hash`` is UNIQUE, so ``add`` is idempotent
- embeddings are float32 blobs (``array('f').tobytes()``); cosine is pure Python
  (no numpy on this machine)
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import unicodedata
from array import array
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA_VERSION = "1"
DEFAULT_TRUST = 0.6
DEFAULT_MIN_TRUST = 0.35
VALID_KINDS = ("told", "inferred", "rule")

# Arabic letter folding after diacritics are stripped — improves matching between
# spelling variants (أ/ا، ة/ه، ى/ي).
_ARABIC_FOLD = str.maketrans(
    {
        "\u0623": "\u0627",  # أ → ا
        "\u0625": "\u0627",  # إ → ا
        "\u0622": "\u0627",  # آ → ا
        "\u0649": "\u064a",  # ى → ي
        "\u0629": "\u0647",  # ة → ه
        "\u0624": "\u0648",  # ؤ → و
        "\u0626": "\u064a",  # ئ → ي
        "\u0640": "",  # tatweel
    }
)

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_ENTITY_LATIN = re.compile(r"(?<![\w])[A-Z][A-Za-z0-9_.&+-]{1,}")

_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have he her him his how i if in into is it its
    me my no not of on or our out she so that the their them then there these they this to too us was we were what when
    where which who why will with would you your should about please tell say
    في من على عن الى إلى ان أن إن ما لا هو هي هم هذا هذه كان كانت قد كل يا مع ذلك التي الذي الذين
    """.split()
)

_ENTITY_STOP = frozenset(
    "i the my if it we you but and this that yes no so to in on at is are was were be been he she they his her "
    "there here what when where who why how not all any may can will just like ok okay thanks".split()
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS facts (
  id            INTEGER PRIMARY KEY,
  text          TEXT NOT NULL,
  text_norm     TEXT NOT NULL,
  kind          TEXT NOT NULL DEFAULT 'told' CHECK (kind IN ('told','inferred','rule')),
  trust         REAL NOT NULL DEFAULT 0.6,
  pinned        INTEGER NOT NULL DEFAULT 0,
  valid_from    TEXT NOT NULL,
  valid_to      TEXT,
  superseded_by INTEGER,
  source        TEXT,
  source_date   TEXT,
  created_at    TEXT NOT NULL,
  last_seen     TEXT,
  text_hash     TEXT NOT NULL UNIQUE,
  embedding     BLOB
);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
  text_norm, content='facts', content_rowid='id',
  tokenize='unicode61 remove_diacritics 1'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, text_norm) VALUES (new.id, new.text_norm);
END;

CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text_norm) VALUES ('delete', old.id, old.text_norm);
END;

CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text_norm ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text_norm) VALUES ('delete', old.id, old.text_norm);
  INSERT INTO facts_fts(rowid, text_norm) VALUES (new.id, new.text_norm);
END;

CREATE TABLE IF NOT EXISTS entities (
  id        INTEGER PRIMARY KEY,
  name      TEXT NOT NULL,
  name_norm TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS fact_entities (
  fact_id   INTEGER NOT NULL,
  entity_id INTEGER NOT NULL,
  PRIMARY KEY (fact_id, entity_id)
);

CREATE TABLE IF NOT EXISTS fact_history (
  id      INTEGER PRIMARY KEY,
  fact_id INTEGER NOT NULL,
  action  TEXT NOT NULL,
  detail  TEXT,
  at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalise(text: str) -> str:
    """Casefold, strip diacritics, fold Arabic letter variants, collapse whitespace."""
    s = unicodedata.normalize("NFKC", text or "").casefold()
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.translate(_ARABIC_FOLD)
    return _WS.sub(" ", s).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()


def tokens(text: str, *, min_len: int = 3, drop_stop: bool = True) -> list[str]:
    out: list[str] = []
    for t in _TOKEN.findall(normalise(text)):
        if len(t) < min_len:
            continue
        if drop_stop and t in _STOPWORDS:
            continue
        if t not in out:
            out.append(t)
    return out


def extract_entities(text: str) -> list[str]:
    """Cheap, deterministic entity pick-up: capitalised Latin words and #hashtags."""
    found: list[str] = []
    for m in _ENTITY_LATIN.findall(text or ""):
        if m.lower() in _ENTITY_STOP:
            continue
        if m not in found:
            found.append(m)
    for m in re.findall(r"#([\w\u0600-\u06FF]{2,40})", text or ""):
        if m not in found:
            found.append(m)
    return found[:12]


def pack_vec(vec: Iterable[float]) -> bytes:
    return array("f", vec).tobytes()


def unpack_vec(blob: bytes) -> array:
    a = array("f")
    a.frombytes(blob)
    return a


def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    a = array("f", a)
    b = array("f", b)
    if not a or len(a) != len(b):
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------

class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    # -- connection -------------------------------------------------------

    @contextmanager
    def _conn(self):
        """Open → yield → close. (``with sqlite3.connect(...)`` commits but never closes;
        on Windows an open handle locks the file.)"""
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        try:
            yield conn
        finally:
            conn.close()

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (SCHEMA_VERSION,),
            )
            conn.commit()

    # -- writes -----------------------------------------------------------

    def _insert_fact(
        self,
        conn: sqlite3.Connection,
        text: str,
        *,
        kind: str,
        trust: float,
        pinned: int,
        source: Optional[str],
        source_date: Optional[str],
        entities: Optional[Iterable[str]],
        valid_from: Optional[str],
    ) -> int:
        """Insert on one open connection; returns the existing id when the text is a duplicate."""
        if kind not in VALID_KINDS:
            raise ValueError(f"invalid kind: {kind!r}")
        text = (text or "").strip()
        if not text:
            raise ValueError("empty fact text")
        h = text_hash(text)
        ts = now_iso()
        row = conn.execute("SELECT id FROM facts WHERE text_hash = ?", (h,)).fetchone()
        if row:
            return int(row["id"])
        cur = conn.execute(
            "INSERT INTO facts (text, text_norm, kind, trust, pinned, valid_from, source, source_date, created_at, text_hash)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (text, normalise(text), kind, float(trust), 1 if pinned else 0,
             valid_from or ts, source, source_date, ts, h),
        )
        fid = int(cur.lastrowid)
        self._link(conn, fid, list(entities) if entities is not None else extract_entities(text))
        return fid

    def add(
        self,
        text: str,
        *,
        kind: str = "told",
        trust: float = DEFAULT_TRUST,
        pinned: int = 0,
        source: Optional[str] = None,
        source_date: Optional[str] = None,
        entities: Optional[Iterable[str]] = None,
        valid_from: Optional[str] = None,
    ) -> int:
        """Insert a fact; if the same text is already stored, return the existing id."""
        with self._conn() as conn:
            fid = self._insert_fact(
                conn, text, kind=kind, trust=trust, pinned=pinned, source=source,
                source_date=source_date, entities=entities, valid_from=valid_from,
            )
            conn.commit()
            return fid

    def _link(self, conn: sqlite3.Connection, fact_id: int, names: Iterable[str]) -> None:
        for name in names:
            name = (name or "").strip()
            if not name:
                continue
            nn = normalise(name)
            if not nn:
                continue
            conn.execute(
                "INSERT INTO entities(name, name_norm) VALUES (?, ?) ON CONFLICT(name_norm) DO NOTHING",
                (name, nn),
            )
            eid = conn.execute("SELECT id FROM entities WHERE name_norm = ?", (nn,)).fetchone()["id"]
            conn.execute(
                "INSERT OR IGNORE INTO fact_entities(fact_id, entity_id) VALUES (?, ?)",
                (fact_id, eid),
            )

    def _history(self, conn: sqlite3.Connection, fact_id: int, action: str, detail: Optional[str] = None) -> None:
        conn.execute(
            "INSERT INTO fact_history(fact_id, action, detail, at) VALUES (?, ?, ?, ?)",
            (fact_id, action, detail, now_iso()),
        )

    def supersede(
        self,
        old_id: int,
        new_text: str,
        *,
        kind: Optional[str] = None,
        trust: Optional[float] = None,
        source: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> int:
        """Mark ``old_id`` as no longer valid and add ``new_text`` as its successor."""
        ts = now_iso()
        with self._conn() as conn:
            old = conn.execute("SELECT * FROM facts WHERE id = ?", (old_id,)).fetchone()
            if old is None:
                raise KeyError(f"no fact with id {old_id}")
            new_id = self._insert_fact(
                conn, new_text,
                kind=kind or old["kind"],
                trust=old["trust"] if trust is None else trust,
                pinned=int(old["pinned"] or 0),
                source=source or "supersede",
                source_date=None,
                entities=None,
                valid_from=None,
            )
            if new_id == old_id:
                return old_id
            conn.execute(
                "UPDATE facts SET valid_to = ?, superseded_by = ? WHERE id = ? AND valid_to IS NULL",
                (ts, new_id, old_id),
            )
            self._history(conn, old_id, "superseded", reason or f"→ #{new_id}")
            self._history(conn, new_id, "supersedes", f"#{old_id}")
            conn.commit()
            return new_id

    def correct(self, old_id: int, new_text: str, why: Optional[str] = None) -> int:
        new_id = self.supersede(old_id, new_text, source="correction", reason=why or "corrected")
        with self._conn() as conn:
            self._history(conn, old_id, "corrected", why)
            conn.commit()
        return new_id

    def retire(self, fid: int, reason: Optional[str] = None) -> bool:
        ts = now_iso()
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE facts SET valid_to = ? WHERE id = ? AND valid_to IS NULL", (ts, fid)
            )
            if cur.rowcount:
                self._history(conn, fid, "retired", reason)
            conn.commit()
            return bool(cur.rowcount)

    def touch(self, ids: Iterable[int]) -> None:
        ids = list(ids)
        if not ids:
            return
        ts = now_iso()
        with self._conn() as conn:
            conn.executemany("UPDATE facts SET last_seen = ? WHERE id = ?", [(ts, i) for i in ids])
            conn.commit()

    def set_embedding(self, fid: int, vec: Iterable[float]) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE facts SET embedding = ? WHERE id = ?", (pack_vec(vec), fid))
            conn.commit()

    def set_meta(self, key: str, value: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
            conn.commit()

    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default

    # -- reads ------------------------------------------------------------

    def get(self, fid: int) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (fid,)).fetchone()
        return dict(row) if row else None

    def find_by_text(self, text: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM facts WHERE text_hash = ?", (text_hash(text),)).fetchone()
        return dict(row) if row else None

    def search_terms(self, query: str, k: int = 10, *, min_trust: float = 0.0) -> list[dict]:
        toks = tokens(query)
        if not toks:
            return []
        # prefix match ("answer"* hits "answers"); a plural token also tries its stem
        terms: list[str] = []
        for t in toks:
            terms.append(f'"{t}"*')
            if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
                terms.append(f'"{t[:-1]}"*')
        match = " OR ".join(dict.fromkeys(terms))
        sql = (
            "SELECT f.*, bm25(facts_fts) AS rank FROM facts_fts "
            "JOIN facts f ON f.id = facts_fts.rowid "
            "WHERE facts_fts MATCH ? AND f.valid_to IS NULL AND f.trust >= ? "
            "ORDER BY rank LIMIT ?"
        )
        with self._conn() as conn:
            rows = conn.execute(sql, (match, min_trust, k)).fetchall()
        return [dict(r) for r in rows]

    def search_vector(self, qvec: Iterable[float], k: int = 10, *, min_score: float = 0.45, min_trust: float = 0.0) -> list[tuple[dict, float]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM facts WHERE valid_to IS NULL AND embedding IS NOT NULL AND trust >= ?",
                (min_trust,),
            ).fetchall()
        scored: list[tuple[dict, float]] = []
        for r in rows:
            d = dict(r)
            s = cosine(qvec, unpack_vec(d["embedding"]))
            if s >= min_score:
                scored.append((d, s))
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored[:k]

    def needs_embedding(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM facts WHERE valid_to IS NULL AND embedding IS NULL ORDER BY id LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def per_entity(self, entity: str, k: int = 10) -> list[dict]:
        nn = normalise(entity)
        if not nn:
            return []
        sql = (
            "SELECT f.* FROM facts f JOIN fact_entities fe ON fe.fact_id = f.id "
            "JOIN entities e ON e.id = fe.entity_id "
            "WHERE e.name_norm = ? AND f.valid_to IS NULL ORDER BY f.id DESC LIMIT ?"
        )
        with self._conn() as conn:
            rows = conn.execute(sql, (nn, k)).fetchall()
        return [dict(r) for r in rows]

    def entities_in(self, query: str) -> list[str]:
        """Entity names whose normalised form appears in the normalised query."""
        qn = normalise(query)
        if not qn:
            return []
        with self._conn() as conn:
            rows = conn.execute("SELECT name, name_norm FROM entities").fetchall()
        hits = [r["name"] for r in rows if len(r["name_norm"]) >= 3 and r["name_norm"] in qn]
        return hits[:5]

    def contradictions(self, *, min_overlap: float = 0.6) -> list[dict]:
        """Active fact pairs about the same entity that share most of their words but differ."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT f.id, f.text, f.text_norm, f.kind, f.trust, f.source_date, e.name AS entity "
                "FROM facts f JOIN fact_entities fe ON fe.fact_id = f.id "
                "JOIN entities e ON e.id = fe.entity_id WHERE f.valid_to IS NULL"
            ).fetchall()
        by_entity: dict[str, list[dict]] = {}
        for r in rows:
            by_entity.setdefault(r["entity"], []).append(dict(r))
        seen: set[tuple[int, int]] = set()
        out: list[dict] = []
        for entity, facts in by_entity.items():
            if len(facts) < 2:
                continue
            sets = {f["id"]: set(tokens(f["text"], min_len=2, drop_stop=True)) for f in facts}
            for i, a in enumerate(facts):
                for b in facts[i + 1:]:
                    key = (min(a["id"], b["id"]), max(a["id"], b["id"]))
                    if key in seen:
                        continue
                    ta, tb = sets[a["id"]], sets[b["id"]]
                    if not ta or not tb or ta == tb:
                        continue
                    overlap = len(ta & tb) / len(ta | tb)
                    if overlap >= min_overlap:
                        seen.add(key)
                        out.append({"a": a, "b": b, "entity": entity, "overlap": round(overlap, 2)})
        return out

    def count(self, *, active_only: bool = False) -> int:
        sql = "SELECT COUNT(*) AS c FROM facts"
        if active_only:
            sql += " WHERE valid_to IS NULL"
        with self._conn() as conn:
            return int(conn.execute(sql).fetchone()["c"])

    def all_facts(self, *, active_only: bool = False, limit: int = 5000) -> list[dict]:
        sql = "SELECT * FROM facts"
        if active_only:
            sql += " WHERE valid_to IS NULL"
        sql += " ORDER BY id LIMIT ?"
        with self._conn() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
        return [dict(r) for r in rows]

    def history(self, fid: int) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT action, detail, at FROM fact_history WHERE fact_id = ? ORDER BY id", (fid,)
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        with self._conn() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM facts").fetchone()["c"]
            active = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE valid_to IS NULL").fetchone()["c"]
            embedded = conn.execute("SELECT COUNT(*) AS c FROM facts WHERE embedding IS NOT NULL").fetchone()["c"]
            entities = conn.execute("SELECT COUNT(*) AS c FROM entities").fetchone()["c"]
        return {
            "total": total,
            "active": active,
            "embedded": embedded,
            "entities": entities,
            "db": str(self.path),
        }
