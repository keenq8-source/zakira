from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

from zakira.migrate_mnemosyne import migrate, parse_entry  # noqa: E402
from zakira.store import Store  # noqa: E402

SAMPLE = """---
id: abc123
date: 2026-12-14T11:10:33Z
category: project
tags: rsi, test
source: tool
---

# A title line

Body sentence one about Sam's setup.
"""

SAMPLE2 = """---
id: def456
date: 2026-12-20T09:00:00Z
category: preference
---

Second entry about fragrance.
"""


class MigrateTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.vault = root / "vault"
        (self.vault / "2026-12").mkdir(parents=True)
        (self.vault / "2026-12" / "2026-12-14-a.md").write_text(SAMPLE, encoding="utf-8")
        (self.vault / "2026-12" / "2026-12-20-b.md").write_text(SAMPLE2, encoding="utf-8")
        self.db = root / "z.db"

    def tearDown(self):
        self._tmp.cleanup()

    def test_parse_entry(self):
        fm, text = parse_entry(self.vault / "2026-12" / "2026-12-14-a.md")
        self.assertEqual(fm["category"], "project")
        self.assertTrue(text.startswith("Body sentence one"))
        self.assertNotIn("# A title line", text)

    def test_migrate_and_idempotent(self):
        r1 = migrate(self.vault, self.db)
        self.assertEqual(r1["total"], 2)
        self.assertEqual(r1["added"], 2)
        store = Store(self.db)
        self.assertEqual(store.count(), 2)
        row = store.search_terms("fragrance")[0]
        self.assertEqual(row["source_date"], "2026-12-20")
        self.assertTrue(row["source"].startswith("mnemosyne:2026-12/"))
        r2 = migrate(self.vault, self.db)
        self.assertEqual(r2["added"], 0)
        self.assertEqual(r2["skipped"], 2)
        self.assertEqual(store.count(), 2)

    def test_dry_run_writes_nothing(self):
        r = migrate(self.vault, self.db, dry_run=True)
        self.assertEqual(r["added"], 2)
        self.assertEqual(Store(self.db).count(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
