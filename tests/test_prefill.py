"""Checks the prompt-reading kernels against numpy. Runs on an emulator, or on the card with REAL_GPU=1."""

import unittest

import numpy as np

from engine.four_bit import BLOCK, restore, to_strips
from engine.prefill import I2F, SHAPES, SUPER, multiply, multiply_few, padded, round_activations
from tests.emulated_gpu import test_gpu


def random_blocks(rows, columns, rng):
    """Random but valid 4-bit weights."""
    blocks = np.zeros((rows, columns // 256), BLOCK)
    blocks["scales"] = rng.integers(0, 256, blocks["scales"].shape, "u1")
    blocks["qs"] = rng.integers(0, 256, blocks["qs"].shape, "u1")
    blocks["d"] = rng.uniform(1e-4, 4e-4, blocks.shape)
    blocks["dmin"] = blocks["d"] * 7.5  # keeps the weights roughly centred on zero, like a real model
    return blocks


def reference(blocks, x, per):
    """Round activations with one scale per `per` values, then multiply in float64."""
    groups = x.reshape(len(x), -1, per)
    step = np.abs(groups).max(-1, keepdims=True) / np.float32(127)
    q = np.rint(groups * np.divide(np.float32(1), step, out=np.zeros_like(step), where=step > 0))
    return (q.astype(np.float64) * step).reshape(x.shape) @ restore(blocks).astype(np.float64).T


class PrefillTest(unittest.TestCase):
    def run_kernel(self, blocks, x, version):
        gpu, tokens, (rows, groups) = test_gpu(), len(x), blocks.shape
        weights, activations = gpu.upload(to_strips(blocks)), gpu.empty(padded(tokens) * groups * 256 * 4)
        gpu.write(activations, x)
        rounded, out = gpu.empty(padded(tokens) // 8 * groups * version.rounded), gpu.empty(padded(tokens) * rows * 4)
        round_activations(gpu, activations, rounded, tokens, groups * 256, version)
        multiply(gpu, weights, rounded, out, tokens, rows, groups * 256, version)
        return gpu.download(out, (tokens, rows))

    def check(self, blocks, x):
        for version, per in (I2F, 32), (SUPER, 256):
            want = reference(blocks, x, per)
            error = np.square(self.run_kernel(blocks, x, version) - want).sum() / np.square(want).sum()
            self.assertLess(error, 1e-11, version.multiply)

    def test_matches_numpy(self):
        for rows, tokens, columns in (128, 128, 256), (256, 100, 768), (128, 256, 512):
            with self.subTest(rows=rows, tokens=tokens, columns=columns):
                rng = np.random.default_rng(0)
                x = rng.standard_normal((tokens, columns)).astype(np.float32)
                x[:, 5] *= 40  # real activations have a few very large channels
                x[1] = 0       # and an all-zero vector must not divide by zero
                self.check(random_blocks(rows, columns, rng), x)

    def test_extreme_values(self):
        """The largest possible integers everywhere must not overflow."""
        blocks = random_blocks(128, 512, np.random.default_rng(0))
        blocks["scales"], blocks["qs"] = 255, 255
        self.check(blocks, np.where(np.arange(128)[:, None] % 2, 1.0, -1.0).repeat(512, 1).astype(np.float32))

    def test_small_blocks(self):
        """Every block shape must give what mul_mat_super gives, to the last bit."""
        gpu, rng, tokens, rows, columns = test_gpu(), np.random.default_rng(0), 40, 256, 512
        weights = gpu.upload(to_strips(random_blocks(rows, columns, rng)))
        x, rounded = gpu.empty(128 * columns * 4), gpu.empty(16 * columns // 256 * SUPER.rounded)
        gpu.write(x, rng.standard_normal((tokens, columns)).astype(np.float32))
        round_activations(gpu, x, rounded, tokens, columns)
        results = []
        for shape in SHAPES:
            out = gpu.empty(128 * rows * 4)
            multiply_few(gpu, weights, rounded, out, tokens, rows, columns, shape)
            results.append(gpu.download(out, (tokens, rows)))
        self.assertTrue(results[0].any())
        for shape, result in zip(SHAPES[1:], results[1:]):
            self.assertTrue((result == results[0]).all(), (shape.rows, shape.columns))

    def test_too_much_shared_memory(self):
        with self.assertRaises(RuntimeError):
            test_gpu().launch("prefill.cu", "mul_mat_super", 1, 512, 100 * 1024, *[test_gpu().empty(64)] * 3, 128, 128, 256)


if __name__ == "__main__":
    unittest.main()
