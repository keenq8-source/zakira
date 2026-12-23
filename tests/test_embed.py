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

from zakira import embed  # noqa: E402
from zakira.store import cosine, pack_vec, unpack_vec  # noqa: E402


class EmbedTest(unittest.TestCase):
    def test_cosine_identical_and_orthogonal(self):
        v = [1.0, 0.0, 0.0]
        self.assertAlmostEqual(cosine(v, v), 1.0, places=6)
        self.assertAlmostEqual(cosine(v, [0.0, 1.0, 0.0]), 0.0, places=6)

    def test_pack_roundtrip(self):
        v = [0.5, -0.25, 0.125, 0.0]
        self.assertEqual(list(unpack_vec(pack_vec(v))), v)

    def test_is_up_false_on_dead_port(self):
        self.assertFalse(embed.is_up(base="http://127.0.0.1:1"))

    def test_embed_parses_ollama_shape(self):
        fake = {"embeddings": [[0.1, 0.2, 0.3]]}
        with mock.patch.object(embed, "_post_json", return_value=fake):
            self.assertEqual(embed.embed("hello"), [0.1, 0.2, 0.3])

    def test_embed_none_when_down(self):
        with mock.patch.object(embed, "_post_json", return_value=None):
            self.assertIsNone(embed.embed("hello"))
        self.assertIsNone(embed.embed(""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
