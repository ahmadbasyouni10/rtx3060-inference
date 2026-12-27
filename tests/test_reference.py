"""Compares our CPU model with scores and answers recorded from Hugging Face Transformers. Needs `python download.py` first."""

import json
import unittest
from pathlib import Path

import numpy as np

from engine.model_file import ModelFile
from engine.reference import Reference
from generate import END, generate

EXPECTED = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Reference(ModelFile("models/Qwen3-0.6B"))

    def setUp(self):
        self.model.clear()

    def test_same_scores(self):
        for chat in EXPECTED["chats"]:
            self.model.clear()
            scores = self.model.forward(chat["prompt"])[::1000]
            np.testing.assert_allclose(scores, chat["scores"], atol=2e-3)

    def test_same_answers(self):
        for chat in EXPECTED["chats"]:
            self.model.clear()
            want = [t for t in chat["answer"] if t not in END]
            self.assertEqual(list(generate(self.model, chat["prompt"], len(want))), want)

    def test_cache_does_not_change_the_result(self):
        """Reading a prompt in one go, in chunks, or token by token must agree."""
        tokens = EXPECTED["chats"][2]["prompt"]
        whole = self.model.forward(tokens)
        for size in (1, 7):
            self.model.clear()
            for i in range(0, len(tokens), size):
                scores = self.model.forward(tokens[i : i + size])
            np.testing.assert_allclose(scores, whole, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
