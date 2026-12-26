"""Checks Flash Attention against numpy. Runs on an emulator, or on the card with REAL_GPU=1."""

import unittest

import numpy as np

from engine.attention import Attention
from engine.reference import rms_norm, softmax
from tests.emulated_gpu import test_gpu

EPS = 1e-6


class Case:
    """Random queries, keys and values: `past` tokens already in the cache, then `count` new ones."""

    def __init__(self, gpu, heads, kv_heads, past, count, seed=0):
        rng = np.random.default_rng(seed)
        self.gpu, self.past, self.count, self.heads, self.kv_heads = gpu, past, count, heads, kv_heads
        total = past + count
        draw = lambda n, h: rng.standard_normal((n, h, 128)).astype(np.float32)
        self.q, self.k, self.v = draw(count, heads), draw(total, kv_heads), draw(total, kv_heads)
        self.q_scale, self.k_scale = rng.uniform(1, 3, (2, 128)).astype(np.float32)
        angle = np.outer(np.arange(total), 1000000 ** (-np.arange(0, 128, 2) / 128))
        self.turns = np.stack([np.cos(angle), np.sin(angle)], -1).astype(np.float32)
        self.attention = Attention(gpu, heads, kv_heads, total + 5)

        cache = gpu.empty(self.attention.cache_bytes)
        queries, out = gpu.empty(self.attention.query_bytes(total)), gpu.empty(count * heads * 128 * 4)
        qs, ks, turns = gpu.upload(self.q_scale), gpu.upload(self.k_scale), gpu.upload(self.turns)
        k, v = gpu.upload(self.k), gpu.upload(self.v)
        if past:  # fills the cache. The queries of these tokens do not matter
            unused = gpu.empty(past * heads * 128 * 4)
            self.attention.store(unused, k, v, qs, ks, turns, queries, cache, past, 0, EPS)
        skip = past * kv_heads * 128 * 4
        self.attention.store(gpu.upload(self.q), k + skip, v + skip, qs, ks, turns + past * 512, queries, cache, count, past, EPS)
        self.run = lambda: self.attention.run(queries, cache, out, count, past)
        self.result = lambda: gpu.download(out, (count, heads, 128))

    def rotated(self, x, scale, first):
        x = rms_norm(x, scale, EPS)
        cos, sin = np.moveaxis(self.turns[first : first + len(x), None], -1, 0)
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)

    def expected(self):
        """Plain attention in numpy, on inputs rounded to FP16 like the kernel's."""
        half = lambda x: x.astype(np.float16).astype(np.float32)
        q, k, v = half(self.rotated(self.q, self.q_scale, self.past)), half(self.rotated(self.k, self.k_scale, 0)), half(self.v)
        out = np.empty_like(self.q)
        future = np.triu(np.ones((self.count, len(k)), bool), self.past + 1)
        for head in range(self.heads):
            shared = head // (self.heads // self.kv_heads)
            scores = q[:, head] @ k[:, shared].T / np.float32(np.sqrt(128))
            scores[future] = -np.inf
            out[:, head] = softmax(scores) @ v[:, shared]
        return out


class AttentionTest(unittest.TestCase):
    def check(self, heads, kv_heads, past, count):
        with self.subTest(heads=heads, kv_heads=kv_heads, past=past, count=count):
            case = Case(test_gpu(), heads, kv_heads, past, count)
            case.run()
            want = case.expected()
            self.assertLess(np.abs(case.result() - want).max() / np.abs(want).max(), 2e-3)

    def test_reading(self):
        self.check(4, 2, 0, 40)       # a new text, ending inside a strip
        self.check(8, 2, 37, 70)      # after some past. 4 heads share a cache: 20 query strips need 2 blocks
        self.check(2, 2, 300, 2)      # a short piece after a long past, nothing shared
        self.check(4, 2, 15, 17)

    def test_writing(self):
        for past in 0, 1, 15, 16, 255, 300:  # below, at and above the 256 positions of one round of the 16 warps
            self.check(4, 2, past, 1)
        self.check(4, 1, 20, 1)
        self.check(2, 2, 20, 1)


if __name__ == "__main__":
    unittest.main()
