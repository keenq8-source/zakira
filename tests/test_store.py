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

from zakira.store import Store, cosine, normalise, pack_vec, unpack_vec  # noqa: E402


class StoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "z.db"
        self.store = Store(self.db_path)
        self.store.init()

    def tearDown(self):
        self._tmp.cleanup()

    def test_add_dedupe(self):
        a = self.store.add("Sam prefers short answers")
        b = self.store.add("Sam prefers short answers")
        self.assertEqual(a, b)
        self.assertEqual(self.store.count(), 1)

    def test_supersede_keeps_history(self):
        old = self.store.add("His favourite colour is blue")
        new = self.store.supersede(old, "His favourite colour is green")
        row = self.store.get(old)
        self.assertIsNotNone(row["valid_to"])
        self.assertEqual(row["superseded_by"], new)
        self.assertEqual(self.store.count(active_only=True), 1)
        self.assertEqual(self.store.count(), 2)
        self.assertTrue(self.store.history(old))

    def test_retire(self):
        fid = self.store.add("Old fact that no longer holds true")
        self.assertTrue(self.store.retire(fid, reason="test"))
        self.assertIsNone(self.store.get(fid)["superseded_by"])
        self.assertIsNotNone(self.store.get(fid)["valid_to"])
        self.assertFalse(self.store.retire(fid, reason="again"))

    def test_search_terms_pineapple(self):
        self.store.add("The trail mix is 6.5/10 — the pineapple chunks are sparse")
        hits = self.store.search_terms("pineapple")
        self.assertEqual(len(hits), 1)

    def test_search_terms_respects_validity(self):
        fid = self.store.add("Pineapple pizza is his favourite food")
        self.store.retire(fid)
        self.assertEqual(self.store.search_terms("pineapple"), [])

    def test_invalid_kind_raises(self):
        with self.assertRaises(ValueError):
            self.store.add("some text here", kind="bogus")

    def test_reopen_idempotent(self):
        self.store.add("reopening the store keeps the facts")
        self.store.init()
        self.assertEqual(self.store.count(), 1)

    def test_arabic_search_and_diacritics(self):
        self.store.add("ذَاكِرَة محلية بالعربية")
        self.assertEqual(len(self.store.search_terms("ذاكرة")), 1)

    def test_entities_and_probe(self):
        self.store.add("Sam uses the workshop drill at home")
        self.assertIn("Sam", self.store.entities_in("what does Sam use"))
        hits = self.store.per_entity("Sam")
        self.assertEqual(len(hits), 1)

    def test_contradictions(self):
        self.store.add("Sam lives in Lincoln with his family")
        self.store.add("Sam lives in Dover with his family")
        pairs = self.store.contradictions()
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["entity"], "Sam")

    def test_embedding_roundtrip_and_vector_search(self):
        fid = self.store.add("Vector recall works without numpy installed here")
        vec = [0.1] * 16
        self.store.set_embedding(fid, vec)
        got = unpack_vec(self.store.get(fid)["embedding"])
        self.assertAlmostEqual(cosine(vec, got), 1.0, places=5)
        hits = self.store.search_vector(vec, k=5, min_score=0.5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0]["id"], fid)

    def test_normalise(self):
        self.assertEqual(normalise("  Hello   World "), "hello world")
        self.assertEqual(normalise("ذَاكِرَة"), "ذاكره")
        self.assertEqual(normalise("Hello"), "hello")

    def test_pack_roundtrip(self):
        v = [0.25, -0.5, 1.5]
        self.assertEqual(list(unpack_vec(pack_vec(v))), v)


if __name__ == "__main__":
    unittest.main(verbosity=2)
