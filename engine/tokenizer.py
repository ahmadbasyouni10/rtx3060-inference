"""Piece 2: text to tokens and back.

A model reads numbers, not letters. A token is a common chunk of text with a number, such as " the" = 279.
Splitting text into tokens takes three steps:

    1. cut the text into words, numbers and punctuation
    2. start with single bytes, then keep joining the neighbours that are highest on a list of 151,387 joins
    3. look up the number of each finished chunk

Run `python -m engine.tokenizer "any text"` to see it.
"""

import json
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import regex


def visible_bytes():
    """The file writes each of the 256 byte values as a printable character. For example, a space is written Ġ."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [b for b in range(256) if b not in printable]
    return {b: chr(b) for b in printable} | {b: chr(256 + i) for i, b in enumerate(others)}


class Tokenizer:
    def __init__(self, folder):
        data = json.loads((Path(folder) / "tokenizer.json").read_text(encoding="utf-8"))
        self.ids = data["model"]["vocab"]
        self.joins = {tuple(pair): rank for rank, pair in enumerate(data["model"]["merges"])}
        self.special = {t["content"]: t["id"] for t in data["added_tokens"]}
        self.words = regex.compile(data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"])
        self.special_split = regex.compile("(" + "|".join(map(regex.escape, self.special)) + ")")
        self.to_char = visible_bytes()
        to_byte = {char: byte for byte, char in self.to_char.items()}
        self.token_bytes = {id: bytes(to_byte[c] for c in text) for text, id in self.ids.items()}
        self.token_bytes |= {id: text.encode() for text, id in self.special.items()}
        self.split_word = lru_cache(100_000)(self.split_word)

    def split_word(self, word):
        parts = [self.to_char[b] for b in word.encode("utf-8")]
        while len(parts) > 1:
            best = min(zip(parts, parts[1:]), key=lambda pair: self.joins.get(pair, float("inf")))
            if best not in self.joins:
                break
            joined, i = [], 0
            while i < len(parts):
                if tuple(parts[i : i + 2]) == best:
                    joined.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    joined.append(parts[i])
                    i += 1
            parts = joined
        return [self.ids[part] for part in parts]

    def encode(self, text):
        tokens = []
        for piece in self.special_split.split(text):
            if piece in self.special:
                tokens.append(self.special[piece])
            else:
                for word in self.words.findall(unicodedata.normalize("NFC", piece)):
                    tokens += self.split_word(word)
        return tokens

    def decode(self, tokens):
        # Join bytes first: one emoji or Arabic letter can be spread over several tokens.
        return b"".join(self.token_bytes[t] for t in tokens).decode("utf-8", errors="replace")


def chat_prompt(message):
    """Qwen3 was trained on chats written in this format. The empty think block asks for a direct answer."""
    return f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    tokenizer = Tokenizer("models/Qwen3-0.6B")
    for token in tokenizer.encode(" ".join(sys.argv[1:]) or "The capital of France is"):
        print(f"{token:7}  {tokenizer.decode([token])!r}")


if __name__ == "__main__":
    main()
