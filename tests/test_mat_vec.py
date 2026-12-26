"""Checks the token-writing kernel against numpy. Runs on an emulator, or on the card with REAL_GPU=1."""

import unittest

import numpy as np

from engine.four_bit import restore, to_strips
from engine.mat_vec import mat_vec, size
from tests.emulated_gpu import test_gpu
from tests.test_prefill import random_blocks


class MatVecTest(unittest.TestCase):
    def test_matches_numpy(self):
        """1, 4, 8 and 12 super-blocks per row."""
        for rows, columns in (128, 256), (256, 1024), (128, 2048), (128, 3072):
            with self.subTest(rows=rows, columns=columns):
                gpu, rng = test_gpu(), np.random.default_rng(columns)
                blocks, x = random_blocks(rows, columns, rng), rng.standard_normal(columns).astype(np.float32)
                x[5] *= 40
                out = gpu.empty(rows * 4)
                mat_vec(gpu, gpu.upload(to_strips(blocks)), gpu.upload(x), out, rows, columns)
                want = restore(blocks).astype(np.float64) @ x
                error = np.square(gpu.download(out, rows) - want).sum() / np.square(want).sum()
                self.assertLess(error, 1e-11)

    def test_every_number_of_warps(self):
        gpu, rng, (rows, columns) = test_gpu(), np.random.default_rng(0), (128, 1280)
        blocks, x = random_blocks(rows, columns, rng), rng.standard_normal(columns).astype(np.float32)
        weights, vector, want = gpu.upload(to_strips(blocks)), gpu.upload(x), restore(blocks).astype(np.float64) @ x
        for warps in 4, 8, 16:
            with self.subTest(warps=warps):
                out = gpu.empty(rows * 4)
                gpu.launch("mat_vec.cu", "mat_vec", *size(rows, columns, each=warps), weights, vector, out, columns)
                self.assertLess(np.square(gpu.download(out, rows) - want).sum() / np.square(want).sum(), 1e-11)


if __name__ == "__main__":
    unittest.main()
