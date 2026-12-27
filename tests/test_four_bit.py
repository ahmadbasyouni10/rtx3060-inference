import unittest

import numpy as np

from engine.four_bit import quantize, restore
from engine.model_file import ModelFile


class FourBitTest(unittest.TestCase):
    def test_error_is_small(self):
        table = ModelFile("models/Qwen3-0.6B").table("model.layers.5.self_attn.q_proj.weight")
        blocks = quantize(table)
        self.assertEqual(blocks.nbytes, table.size // 256 * 144)
        self.assertLess(np.square(restore(blocks) - table).sum() / np.square(table).sum(), 0.01)

    def test_exact_when_the_weights_fit(self):
        """Weights that already sit on 16 even steps must come back unchanged."""
        table = np.tile(np.arange(16, dtype=np.float32) * 0.25, (2, 16))
        np.testing.assert_allclose(restore(quantize(table)), table, atol=2e-3)

    def test_zeros(self):
        self.assertFalse(restore(quantize(np.zeros((1, 256), np.float32))).any())


if __name__ == "__main__":
    unittest.main()
