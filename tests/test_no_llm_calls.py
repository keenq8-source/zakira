"""The no-LLM guard: the plugin must not call any model provider, ever."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: F401,E402

PLUGIN_DIR = Path(__file__).resolve().parents[1]

BANNED = ("openai", "anthropic", "litellm", "httpx", "aiohttp", "google.generativeai", "google.genai", "transformers", "ollama_client")

# The Ollama *client package* is banned; talking to the local Ollama over HTTP in
# embed.py is the one allowed network path.
BANNED_IMPORTS = ("import ollama", "from ollama")

# "requests" is banned as an import anywhere; "urllib" may appear in embed.py only.
NETWORK_IMPORTS = ("import requests", "from requests", "import urllib", "from urllib", "import socket")


def _sources():
    for p in sorted(PLUGIN_DIR.glob("*.py")):
        yield p, p.read_text(encoding="utf-8")


class NoLLMCallTest(unittest.TestCase):
    def test_no_model_provider_imports(self):
        for path, src in _sources():
            low = src.lower()
            for word in BANNED:
                with self.subTest(file=path.name, word=word):
                    self.assertNotIn(word, low, msg=f"{path.name} mentions {word!r}")
            for needle in BANNED_IMPORTS:
                with self.subTest(file=path.name, needle=needle):
                    self.assertNotIn(needle, low, msg=f"{path.name} has {needle!r}")

    def test_network_code_only_in_embed(self):
        for path, src in _sources():
            if path.name == "embed.py":
                continue
            for needle in NETWORK_IMPORTS:
                with self.subTest(file=path.name, needle=needle):
                    self.assertNotIn(needle, src, msg=f"{path.name} has {needle!r}")
            self.assertNotIn("11434", src, msg=f"{path.name} mentions the Ollama port")

    def test_prefetch_does_not_raise_when_http_fails(self):
        from zakira import ZakiraProvider, embed as embed_mod

        def boom(*a, **k):
            raise RuntimeError("no network")

        with tempfile.TemporaryDirectory() as tmp:
            p = ZakiraProvider(config={})
            p.initialize("s1", hermes_home=tmp)
            p.sync_turn("I prefer short answers", "ok", session_id="s1")
            with mock.patch.object(embed_mod, "is_up", side_effect=boom):
                out = p.prefetch("how should you answer me?")
            self.assertIn("short answers", out)  # FTS still works
            p.shutdown()


if __name__ == "__main__":
    unittest.main(verbosity=2)
