"""Checks the token-writing kernel against numpy. Runs on an emulator, or on the card with REAL_GPU=1."""

import unittest

import numpy as np

from engine.four_bit import restore, to_strips
from engine.mat_vec import mat_vec
from tests.emulated_gpu import test_gpu
from tests.test_prefill import random_blocks


class MatVecTest(unittest.TestCase):
    def test_matches_numpy(self):
        """Fewer, exactly as many, and more super-blocks per row than the 8 warps of a block."""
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


if __name__ == "__main__":
    unittest.main()
