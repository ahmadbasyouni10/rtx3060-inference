"""Checks the kernels that do several steps at once. Emulator, or the card with REAL_GPU=1."""

import unittest

import numpy as np

from engine.attention import Attention
from engine.four_bit import restore, to_strips
from engine.mat_vec import size
from engine.reference import rms_norm
from tests.emulated_gpu import test_gpu
from tests.test_prefill import random_blocks

EPS = 1e-6
SHAPES = (128, 256), (256, 2048), (128, 3072)  # 1, 8 and 12 super-blocks per row


def groups_of_32(x):
    return np.square(x).reshape(-1, 32).sum(-1)


class OneTokenTest(unittest.TestCase):
    def close(self, ours, want, limit=1e-10):
        self.assertLess(np.square(ours - want).sum() / np.square(want).sum(), limit)

    def test_mat_vec_add(self):
        for rows, columns in SHAPES:
            with self.subTest(rows=rows, columns=columns):
                gpu, rng = test_gpu(), np.random.default_rng(columns)
                blocks = random_blocks(rows, columns, rng)
                vector, x = rng.standard_normal(columns).astype(np.float32), rng.standard_normal(rows).astype(np.float32) * 10
                scale = rng.uniform(1, 3, rows).astype(np.float32)
                on_gpu, scaled, squares = gpu.upload(x), gpu.empty(rows * 4), gpu.empty(rows // 32 * 4)
                gpu.launch("mat_vec.cu", "mat_vec_add", *size(rows, columns), gpu.upload(to_strips(blocks)), gpu.upload(vector), on_gpu,
                           gpu.upload(scale), scaled, squares, columns)
                want = x + restore(blocks).astype(np.float64) @ vector
                self.close(gpu.download(on_gpu, rows), want)
                self.close(gpu.download(scaled, rows), want * scale)
                self.close(gpu.download(squares, rows // 32), groups_of_32(want))

    def test_with_norm(self):
        """The norm in front of the multiply, alone and with both halves of the MLP."""
        for rows, columns in SHAPES:
            with self.subTest(rows=rows, columns=columns):
                gpu, rng = test_gpu(), np.random.default_rng(columns)
                gate, up = random_blocks(rows, columns, rng), random_blocks(rows, columns, rng)
                x, scale = rng.standard_normal((2, columns)).astype(np.float32)
                x *= 7
                both = gpu.upload(np.concatenate([to_strips(gate).reshape(-1), to_strips(up).reshape(-1)]))
                inputs = both, gpu.upload(x * scale), gpu.upload(groups_of_32(x))
                normed, out = rms_norm(x, scale, EPS), gpu.empty(rows * 4)
                g, u = restore(gate).astype(np.float64) @ normed, restore(up).astype(np.float64) @ normed
                gpu.launch("mat_vec.cu", "norm_mat_vec", *size(rows, columns), *inputs, out, columns, EPS)
                self.close(gpu.download(out, rows), g)
                gpu.launch("mat_vec.cu", "norm_mat_vec_gated", *size(rows, columns, 2), *inputs, out, rows, columns, EPS)
                self.close(gpu.download(out, rows), g / (1 + np.exp(-g)) * u)

    def test_attention_step(self):
        """Same cache and same answer as the separate kernels, at the start, middle and end of a strip."""
        for heads, kv_heads in (16, 8), (32, 8), (4, 4):
            for position in 0, 7, 15, 16:
                with self.subTest(heads=heads, kv_heads=kv_heads, position=position):
                    gpu, rng = test_gpu(), np.random.default_rng(position)
                    flash = Attention(gpu, heads, kv_heads, 64)
                    x = gpu.upload(rng.standard_normal((heads + 2 * kv_heads, 128)).astype(np.float32))
                    q_scale, k_scale = (gpu.upload(s) for s in rng.uniform(1, 3, (2, 128)).astype(np.float32))
                    turns = gpu.upload(rng.standard_normal((17, 64, 2)).astype(np.float32))
                    now, past = gpu.upload(np.array([5, position], np.int32)), rng.standard_normal(flash.cache_bytes // 2).astype(np.float16)
                    results = []
                    for together in True, False:
                        queries, cache, out = gpu.empty(flash.query_bytes(1)), gpu.upload(past), gpu.empty(heads * 512)
                        if together:
                            gpu.launch("attention.cu", "attention_step", kv_heads, 512, 35328, x, q_scale, k_scale, turns, queries, cache, now,
                                       out, kv_heads, flash.share, flash.strips, EPS)
                        else:
                            k = x + heads * 512
                            flash.store(x, k, k + kv_heads * 512, q_scale, k_scale, turns + position * 512, queries, cache, 1, position, EPS)
                            flash.run(queries, cache, out, 1, position)
                        results.append((gpu.download(cache, flash.cache_bytes, np.uint8), gpu.download(out, heads * 128)))
                    for one, separate in zip(*results):
                        self.assertTrue(separate.any())
                        np.testing.assert_array_equal(one, separate)


if __name__ == "__main__":
    unittest.main()
