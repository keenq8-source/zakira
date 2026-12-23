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

from zakira.extract import extract_facts  # noqa: E402


class ExtractTest(unittest.TestCase):
    def test_keeps_preference_sentences(self):
        for text in [
            "I like pineapple on pizza.",
            "I prefer short answers, no fluff.",
            "My favourite fragrance house is DUA.",
            "I hate long lists.",
            "From now on reply in Arabic.",
            "Don't use emojis in reports.",
            "أفضل القهوة السوداء بدون سكر.",
            "أحب أسلوب الرد المختصر.",
        ]:
            with self.subTest(text=text):
                self.assertEqual(len(extract_facts(text)), 1, msg=text)

    def test_rejects_questions(self):
        self.assertEqual(extract_facts("Do you remember that I like coffee?"), [])
        self.assertEqual(extract_facts("هل تحب القهوة؟"), [])

    def test_rejects_agreement(self):
        self.assertEqual(extract_facts("I like that, sounds good"), [])
        self.assertEqual(extract_facts("thank you so much"), [])
        self.assertEqual(extract_facts("I like it"), [])

    def test_rejects_short_and_no_cue(self):
        self.assertEqual(extract_facts("ok"), [])
        self.assertEqual(extract_facts("hi"), [])
        self.assertEqual(extract_facts("The weather is nice today."), [])
        self.assertEqual(extract_facts(""), [])

    def test_multiple_sentences(self):
        out = extract_facts("I prefer dark mode. The sky is blue. I hate pop-ups.")
        self.assertEqual(len(out), 2)
        self.assertIn("I prefer dark mode.", out)
        self.assertIn("I hate pop-ups.", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
