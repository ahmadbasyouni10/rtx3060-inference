"""Checks the kernels that do several steps at once against the separate ones. Emulator, or the card with REAL_GPU=1."""

import unittest

import numpy as np

from engine.attention import Attention
from engine.four_bit import restore, to_strips
from tests.emulated_gpu import test_gpu
from tests.test_prefill import random_blocks

EPS = 1e-6


class OneTokenTest(unittest.TestCase):
    def test_add_norm(self):
        gpu, rng = test_gpu(), np.random.default_rng(0)
        x, y, scale = rng.standard_normal((3, 1024)).astype(np.float32)
        on_gpu, out = gpu.upload(x), gpu.empty(4096)
        gpu.launch("steps.cu", "add_norm", 1, 256, 32, on_gpu, gpu.upload(y), gpu.upload(scale), out, 1024, EPS)
        total = x + y
        np.testing.assert_allclose(gpu.download(on_gpu, 1024), total, rtol=1e-6)
        np.testing.assert_allclose(gpu.download(out, 1024), total / np.sqrt(np.square(total).mean() + EPS) * scale, rtol=1e-5)

    def test_mat_vec_gated(self):
        """Both matrices in one kernel, for fewer, as many, and more super-blocks per row than 8 warps."""
        for rows, columns in (128, 256), (256, 2048), (128, 3072):
            with self.subTest(rows=rows, columns=columns):
                gpu, rng = test_gpu(), np.random.default_rng(columns)
                gate, up = random_blocks(rows, columns, rng), random_blocks(rows, columns, rng)
                x, out = rng.standard_normal(columns).astype(np.float32), gpu.empty(rows * 4)
                both = gpu.upload(np.concatenate([to_strips(gate).reshape(-1), to_strips(up).reshape(-1)]))
                gpu.launch("mat_vec.cu", "mat_vec_gated", rows // 32, 512, 2048, both, gpu.upload(x), out, rows, columns)
                g, u = restore(gate).astype(np.float64) @ x, restore(up).astype(np.float64) @ x
                want = g / (1 + np.exp(-g)) * u
                error = np.square(gpu.download(out, rows) - want).sum() / np.square(want).sum()
                self.assertLess(error, 1e-10)

    def test_store_one(self):
        """Same bytes in the cache as the three separate kernels, at the start, middle and end of a strip."""
        for heads, kv_heads in (16, 8), (32, 8), (4, 4):
            for position in 0, 7, 15, 16:
                with self.subTest(heads=heads, kv_heads=kv_heads, position=position):
                    gpu, rng = test_gpu(), np.random.default_rng(position)
                    flash = Attention(gpu, heads, kv_heads, 256)
                    x = gpu.upload(rng.standard_normal((heads + 2 * kv_heads, 128)).astype(np.float32))
                    q_scale, k_scale = (gpu.upload(s) for s in rng.uniform(1, 3, (2, 128)).astype(np.float32))
                    turns = gpu.upload(rng.standard_normal((17, 64, 2)).astype(np.float32))
                    now = gpu.upload(np.array([5, position], np.int32))
                    results = []
                    for together in True, False:
                        queries = gpu.upload(np.zeros(flash.query_bytes(1), np.uint8))
                        cache = gpu.upload(np.zeros(flash.cache_bytes, np.uint8))
                        if together:
                            gpu.launch("attention.cu", "store_one", -(-(heads + 2 * kv_heads) // 8), 256, 0, x, q_scale, k_scale, turns,
                                       queries, cache, now, heads, kv_heads, flash.strips, EPS)
                        else:
                            k = x + heads * 512
                            flash.store(x, k, k + kv_heads * 512, q_scale, k_scale, turns + position * 512, queries, cache, 1, position, EPS)
                        results.append((gpu.download(queries, flash.query_bytes(1), np.uint8), gpu.download(cache, flash.cache_bytes, np.uint8)))
                    for one, three in zip(*results):
                        self.assertTrue(three.any())
                        np.testing.assert_array_equal(one, three)

    def test_attention_now(self):
        """The position can come as an argument or from memory."""
        gpu, rng = test_gpu(), np.random.default_rng(1)
        flash = Attention(gpu, 16, 8, 64)
        half = lambda size: gpu.upload(rng.standard_normal(size // 2).astype(np.float16))
        queries, cache = half(flash.query_bytes(1)), half(flash.cache_bytes)
        for position in 0, 21, 63:
            one, now = gpu.empty(8192), gpu.empty(8192)
            flash.run(queries, cache, one, 1, position)
            at = gpu.upload(np.array([5, position], np.int32))
            gpu.launch("attention.cu", "attention_now", 8, 512, 35328, queries, cache, at, now, flash.share, flash.strips)
            np.testing.assert_array_equal(gpu.download(one, 2048), gpu.download(now, 2048))


if __name__ == "__main__":
    unittest.main()
