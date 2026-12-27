"""Runs the whole GPU engine on a tiny random model and compares it with reference.py. No model download.

Runs on an emulator, or on the card with REAL_GPU=1.
"""

import unittest

import numpy as np

from engine.four_bit import quantize, restore
from engine.gpu_model import GpuModel
from engine.reference import Reference
from tests.emulated_gpu import test_gpu


class TinyFile:
    """Qwen3's structure with 2 layers and random weights."""

    config = dict(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=128, hidden_size=256,
                  intermediate_size=512, vocab_size=384, rms_norm_eps=1e-6, rope_theta=1000000, tie_word_embeddings=False)

    def __init__(self):
        rng = np.random.default_rng(0)
        shapes = {"model.embed_tokens": (384, 256), "lm_head": (384, 256), "model.norm": (256,)}
        for i in range(2):
            shapes |= {f"model.layers.{i}.{n}": s for n, s in {
                "input_layernorm": (256,), "post_attention_layernorm": (256,), "self_attn.q_norm": (128,), "self_attn.k_norm": (128,),
                "self_attn.q_proj": (512, 256), "self_attn.k_proj": (256, 256), "self_attn.v_proj": (256, 256), "self_attn.o_proj": (256, 512),
                "mlp.gate_proj": (512, 256), "mlp.up_proj": (512, 256), "mlp.down_proj": (256, 512)}.items()}
        self.index = {}
        for name, shape in shapes.items():
            values = rng.normal(0, 0.06, shape) if len(shape) == 2 else rng.uniform(0.5, 2, shape)
            self.index[name + ".weight"] = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)

    def raw(self, name):
        return self.index[name]

    def table(self, name):
        return (self.raw(name).astype(np.uint32) << 16).view(np.float32)

    def blocks(self, name):
        return quantize(self.table(name))


class RoundedTable:
    """Stands in for a weight table in reference.py and rounds a prompt's activations the way quantize_super does."""

    __array_ufunc__ = None  # makes `x @ table` ask this class

    def __init__(self, table):
        self.table, self.T = restore(quantize(table)), self

    def __rmatmul__(self, x):
        if len(x) == 1:  # writing does not round
            return x @ self.table.T
        groups = x.reshape(len(x), -1, 256)
        step = np.abs(groups).max(-1, keepdims=True) / np.float32(127)
        return (np.rint(groups * (1 / step)) * step).reshape(x.shape) @ self.table.T


class RoundedFile(TinyFile):
    def table(self, name):
        table = super().table(name)
        if table.ndim == 1:
            return table
        # The first and last matrix only ever see one token at a time, which is not rounded.
        return RoundedTable(table) if ".layers." in name else restore(quantize(table))


class Recorder(Reference):
    """Keeps the output of the last layer's MLP, which the GPU engine leaves in its `out` buffer when it reads a prompt."""

    def feed_forward(self, x, layer):
        self.last = super().feed_forward(x, layer)
        return self.last


class GpuModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = GpuModel(TinyFile(), context=700, gpu=test_gpu())
        cls.reference = Recorder(RoundedFile())

    def compare(self, *parts):
        """Read the parts one after another and compare every token.

        Flash Attention works in FP16, so its results differ by a few parts in ten thousand. That is enough to push many
        activations over the edge to the next 8-bit step, and this random model has nothing to smooth it out: nudging
        the reference's own attention by as much moves a typical token by about 2%. A real mistake moves it by far more.
        The strict comparisons are in test_prefill, test_mat_vec and test_attention.
        """
        self.model.clear(), self.reference.clear()
        errors = []
        for tokens in parts:
            got, want = self.model.forward(tokens), self.reference.forward(tokens)
            self.assertLess(np.abs(got - want).max(), 0.15 * np.abs(want).max())
            if len(tokens) == 1:  # one_token.py has no step that leaves the MLP's output behind, so take the scores
                errors.append(np.abs(got - want).max() / np.abs(want).max())
                continue
            last = self.model.gpu.download(self.model.buffer["out"], self.reference.last.shape)
            errors += (np.abs(last - self.reference.last).max(1) / np.abs(self.reference.last).max()).tolist()
        self.assertLess(max(errors), 0.15)
        self.assertLess(np.median(errors), 0.05)

    def tokens(self, count):
        return np.random.default_rng(count).integers(0, 384, count).tolist()

    def test_prompt_then_single_tokens(self):
        self.compare(self.tokens(9), [5], [77], [383])

    def test_prompt_longer_than_one_multiply(self):
        """130 tokens need two column blocks, the second nearly empty."""
        self.compare(self.tokens(130), self.tokens(3))

    def test_prompt_longer_than_a_chunk(self):
        """The engine reads 515 tokens as 512 + 3."""
        tokens = self.tokens(515)
        self.model.clear(), self.reference.clear()
        got = self.model.forward(tokens)
        self.reference.forward(tokens[:512])
        want = self.reference.forward(tokens[512:])
        self.assertLess(np.abs(got - want).max(), 0.15 * np.abs(want).max())

    def test_too_long(self):
        self.model.clear()
        with self.assertRaises(ValueError):
            self.model.forward([1] * 701)


if __name__ == "__main__":
    unittest.main()
