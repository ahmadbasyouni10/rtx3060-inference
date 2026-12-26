"""Writes a small GGUF file, reads it, converts it and reads it again. No download needed."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine.four_bit import quantize, restore
from engine.gguf import F32, Q4_K, Q6_BLOCK, Q6_K, GgufFile, convert, restore_six_bit


def six_bit(rng, rows, columns):
    blocks = np.zeros((rows, columns // 256), Q6_BLOCK)
    for name in ("low", "high"):
        blocks[name] = rng.integers(0, 256, blocks[name].shape, "u1")
    blocks["scales"], blocks["d"] = rng.integers(20, 100, blocks["scales"].shape), 1e-4
    return blocks


class GgufTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path, self.converted = Path(folder.name, "in.gguf"), Path(folder.name, "out.gguf")
        rng = np.random.default_rng(0)
        self.vocabulary = six_bit(rng, 4, 512)
        self.up = quantize(rng.normal(0, 0.05, (2, 256)).astype(np.float32))
        self.norm = rng.standard_normal(512).astype(np.float32)
        tables = [("token_embd.weight", (4, 512), Q6_K, self.vocabulary), ("blk.0.ffn_up.weight", (2, 256), Q4_K, self.up),
                  ("output_norm.weight", (512,), F32, self.norm)]

        text = lambda s: struct.pack(f"<Q{len(s)}s", len(s), s.encode())
        number = lambda name, value: text("qwen3." + name) + struct.pack("<II", 4, value)
        real = lambda name, value: text("qwen3." + name) + struct.pack("<If", 6, value)
        words = text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc")
        settings = [text("general.architecture") + struct.pack("<I", 8) + text("qwen3"), words, number("block_count", 1),
                    number("embedding_length", 512), number("feed_forward_length", 2), number("attention.head_count", 4),
                    number("attention.head_count_kv", 2), number("attention.key_length", 128),
                    real("attention.layer_norm_rms_epsilon", 1e-6), real("rope.freq_base", 1e6)]
        head, body = struct.pack("<4sIQQ", b"GGUF", 3, len(tables), len(settings)) + b"".join(settings), b""
        for name, shape, kind, data in tables:
            head += text(name) + struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape[::-1], kind, len(body))
            body += data.tobytes() + bytes(-data.nbytes % 32)
        self.path.write_bytes(head + bytes(-len(head) % 32) + body)

    def test_read(self):
        file = GgufFile(self.path)
        self.assertEqual(file.settings["tokenizer.ggml.tokens"], ["a", "bc"])
        self.assertEqual((file.config["vocab_size"], file.config["tie_word_embeddings"]), (4, True))
        np.testing.assert_array_equal(file.table("model.layers.0.mlp.up_proj.weight"), restore(self.up))
        np.testing.assert_array_equal(file.table("model.norm.weight"), self.norm)

    def test_convert(self):
        convert(self.path, self.converted)
        file = GgufFile(self.converted)
        self.assertEqual(file.index["model.embed_tokens.weight"][2], Q4_K)
        want = restore_six_bit(self.vocabulary)
        got = file.table("model.embed_tokens.weight")
        self.assertLess(np.square(got - want).sum() / np.square(want).sum(), 0.02)
        np.testing.assert_array_equal(file.raw("model.layers.0.mlp.up_proj.weight"), self.up)
        np.testing.assert_array_equal(file.table("model.norm.weight"), self.norm)


if __name__ == "__main__":
    unittest.main()
