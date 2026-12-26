"""Compares our tokenizer with tokens recorded from Hugging Face. Needs `python download.py` first."""

import json
import unittest
from pathlib import Path

from engine.tokenizer import Tokenizer, chat_prompt

EXPECTED = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer("models/Qwen3-0.6B")

    def test_same_tokens(self):
        for case in EXPECTED["texts"]:
            with self.subTest(text=case["text"]):
                self.assertEqual(self.tokenizer.encode(case["text"]), case["tokens"])
        for chat in EXPECTED["chats"]:
            self.assertEqual(self.tokenizer.encode(chat_prompt(chat["message"])), chat["prompt"])

    def test_round_trip(self):
        text = "Tokens → text → tokens. مرحبا 👩‍💻\n\tdone"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
