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

from zakira import ZakiraProvider  # noqa: E402


class ProviderContractTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = self._tmp.name
        self.provider = ZakiraProvider(config={})
        self.provider.initialize("s1", hermes_home=self.home)

    def tearDown(self):
        self.provider.shutdown()
        self._tmp.cleanup()

    def test_name_and_availability(self):
        self.assertEqual(self.provider.name, "zakira")
        self.assertTrue(self.provider.is_available())

    def test_tool_schema(self):
        schemas = self.provider.get_tool_schemas()
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]["name"], "zakira_memory")
        props = schemas[0]["parameters"]["properties"]
        self.assertIn("action", props)
        self.assertEqual(
            set(props["action"]["enum"]),
            {"search", "add", "correct", "retire", "probe", "contradictions"},
        )

    def test_sync_turn_then_prefetch(self):
        self.provider.sync_turn("I prefer short answers", "ok", session_id="s1")
        out = self.provider.prefetch("what did I say about short answers")
        self.assertIn("short answers", out)
        self.assertIn("#", out)

    def test_greeting_gate(self):
        self.provider.sync_turn("I prefer short answers", "ok", session_id="s1")
        self.assertEqual(self.provider.prefetch("hello"), "")
        self.assertEqual(self.provider.prefetch("hi!"), "")

    def test_prefetch_respects_max_chars(self):
        p = ZakiraProvider(config={"max_prefetch_chars": 400})
        p.initialize("s2", hermes_home=self.home)
        for i in range(8):
            p.handle_tool_call("zakira_memory", {"action": "add", "text": f"Sam likes the number {i} quite a lot"})
        out = p.prefetch("what number does Sam like")
        self.assertLessEqual(len(out), 400)

    def test_tool_add_and_search(self):
        r = self.provider.handle_tool_call(
            "zakira_memory", {"action": "add", "text": "The workshop booking portal runs on port 18765"}
        )
        data = json.loads(r)
        self.assertIn("id", data)
        r2 = self.provider.handle_tool_call("zakira_memory", {"action": "search", "query": "18765"})
        results = json.loads(r2)["results"]
        self.assertTrue(any("18765" in x["text"] for x in results))

    def test_tool_correct_and_retire(self):
        fid = json.loads(self.provider.handle_tool_call(
            "zakira_memory", {"action": "add", "text": "His favourite colour is blue"}
        ))["id"]
        new = json.loads(self.provider.handle_tool_call(
            "zakira_memory", {"action": "correct", "id": fid, "new_text": "His favourite colour is green", "why": "he said so"}
        ))
        self.assertNotEqual(new["id"], fid)
        r = self.provider.handle_tool_call("zakira_memory", {"action": "search", "query": "favourite colour"})
        texts = [x["text"] for x in json.loads(r)["results"]]
        self.assertIn("His favourite colour is green", texts)
        self.assertNotIn("His favourite colour is blue", texts)
        out = json.loads(self.provider.handle_tool_call("zakira_memory", {"action": "retire", "id": new["id"]}))
        self.assertTrue(out["retired"])

    def test_memory_write_mirror_add_replace(self):
        self.provider.on_memory_write("add", "memory", "Always answer in Arabic")
        out = self.provider.prefetch("which language should you answer in")
        self.assertIn("Arabic", out)
        self.provider.on_memory_write(
            "replace", "memory", "Always answer in English", {"previous_content": "Always answer in Arabic"}
        )
        out2 = self.provider.prefetch("which language should you answer in")
        self.assertIn("English", out2)
        self.assertNotIn("Arabic", out2)

    def test_arabic_fact_roundtrip(self):
        self.provider.handle_tool_call("zakira_memory", {"action": "add", "text": "ذاكرة محلية بالعربية"})
        r = self.provider.handle_tool_call("zakira_memory", {"action": "search", "query": "ذاكرة"})
        self.assertTrue(json.loads(r)["results"])

    def test_recall_status(self):
        self.provider.sync_turn("I prefer short answers", "ok", session_id="s1")
        self.provider.prefetch("what did I say about short answers")
        status = self.provider.recall_status()
        self.assertIsNotNone(status)
        self.assertGreaterEqual(status.count, 1)

    def test_prefetch_survives_embed_down(self):
        from zakira import embed as embed_mod

        orig = embed_mod.is_up
        embed_mod.is_up = lambda *a, **k: False
        try:
            self.provider.sync_turn("I prefer short answers", "ok", session_id="s1")
            out = self.provider.prefetch("what did I say about short answers")
            self.assertIn("short answers", out)
        finally:
            embed_mod.is_up = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)
