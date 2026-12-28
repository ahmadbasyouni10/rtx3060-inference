"""Many streams at once must give what each stream gives alone. Runs on an emulator, or on the card with REAL_GPU=1."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bench.many import cpu_engine
from engine.attention import CACHE_STRIP, Attention
from engine.four_bit import quantize, restore
from engine.gpu_model import GpuModel
from engine.many import NOW, PARTS, Many
from engine.prefill import SHAPES
from engine.reference import softmax
from tests.emulated_gpu import test_gpu
from tests.test_attention import EPS, Case
from tests.test_gpu_model import TinyFile


class ManyAttentionTest(unittest.TestCase):
    def check(self, heads, kv_heads, prompt, length, streams, warps):
        """Attention alone against numpy: a shared prompt, then `length` tokens of each stream's own."""
        gpu, share = test_gpu(), heads // kv_heads
        past = Case(gpu, heads, kv_heads, 0, prompt)  # its cache is the prompt's
        rng, half = np.random.default_rng(1), lambda x: x.astype(np.float16).astype(np.float32)
        draw = lambda *shape: rng.standard_normal((*shape, 128)).astype(np.float32)
        q, own_k, own_v = draw(streams, heads), draw(length, streams, kv_heads), draw(length, streams, kv_heads)
        flat = np.ones(128, np.float32)  # no learned scale and no rotation: test_attention covers those
        still = np.tile(np.array([1, 0], np.float32), (max(streams, prompt), 64, 1))
        unit = lambda x: half(x / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS))

        attention = Attention(gpu, heads, kv_heads, prompt + 5)
        ones, turns = gpu.upload(flat), gpu.upload(still)
        cache, queries = gpu.empty(attention.cache_bytes), gpu.empty(attention.query_bytes(max(streams, prompt)))
        attention.store(gpu.upload(past.q), gpu.upload(past.k), gpu.upload(past.v), ones, ones, turns, queries, cache, prompt, 0, EPS)
        own_strips = 2
        own = gpu.empty(streams * kv_heads * own_strips * CACHE_STRIP)
        for p in range(length):
            attention.launch("store_keys", -(-streams * kv_heads // 8), gpu.upload(own_k[p]), ones, turns, own, 1, streams * kv_heads, own_strips, p, EPS)
            attention.launch("store_values", -(-streams * kv_heads // 8), gpu.upload(own_v[p]), own, 1, streams * kv_heads, own_strips, p)
        attention.launch("store_queries", -(-streams * heads // 8), gpu.upload(q), ones, turns, queries, streams, heads, share, EPS)

        now = gpu.upload(np.array([(prompt, length - 1, 0, 0)], NOW))  # the newest token is not counted yet
        want = np.empty_like(q)
        for head in range(heads):
            kv = head // share
            for s in range(streams):
                k, v = np.vstack([unit(past.k[:, kv]), unit(own_k[:, s, kv])]), np.vstack([half(past.v[:, kv]), half(own_v[:, s, kv])])
                want[s, head] = softmax(k @ unit(q[s, head]) / np.float32(np.sqrt(128))) @ v
        for parts in 0, 1, 3, 7:  # 0: attention_own reads the prompt too
            with self.subTest(heads=heads, kv_heads=kv_heads, prompt=prompt, length=length, streams=streams, warps=warps, parts=parts):
                out, state = gpu.empty(q.nbytes), gpu.empty(streams * heads * 8)
                part_state, part_out = gpu.empty(7 * streams * heads * 8), gpu.empty(7 * q.nbytes)
                attention.launch("attention_own", streams * kv_heads, queries, cache, own, out, state, streams, kv_heads, share, attention.strips,
                                 own_strips, now, int(not parts), threads=128, shared=10368)
                if parts:
                    blocks = parts * kv_heads * -(-(-(-streams // 16) * share) // warps)
                    attention.launch("attention_shared", blocks, queries, cache, out, state, streams, kv_heads, share, attention.strips, now,
                                     parts, part_state, part_out, threads=32 * warps, shared=24576 + 4096 * warps)
                if parts > 1:
                    attention.launch("attention_merge", -(-streams * heads // 8), part_state, part_out, out, streams * heads, parts)
                self.assertLess(np.abs(gpu.download(out, q.shape) - want).max() / np.abs(want).max(), 2e-3)

    def test_small_blocks(self):
        self.check(4, 2, prompt=45, length=3, streams=37, warps=4)
        self.check(2, 2, prompt=1, length=17, streams=5, warps=4)

    def test_medium_blocks(self):
        self.check(4, 2, prompt=64, length=1, streams=70, warps=8)
        self.check(4, 1, prompt=33, length=20, streams=20, warps=8)

    def test_large_blocks(self):
        self.check(4, 2, prompt=50, length=2, streams=130, warps=16)


class ManyTest(unittest.TestCase):
    def check(self, prompt_length, streams, together, shape=None, parts=None):
        """Feed each stream its own tokens and compare with GpuModel reading the same text alone.

        `Many` rounds the activations of the written tokens to 8 bits and GpuModel does not, so in this random model the
        results differ by a few percent (see test_gpu_model.py). Mixing up two streams gives errors around 100%.
        """
        rng = np.random.default_rng(prompt_length)
        prompt, own = rng.integers(0, 384, prompt_length).tolist(), rng.integers(0, 384, (3, streams)).astype(np.int32)
        many = Many(TinyFile(), streams=streams, room=4, context=128, gpu=test_gpu())
        many.shape, many.parts = shape, parts
        many.start(prompt, together=together)
        alone = GpuModel(TinyFile(), context=128, gpu=test_gpu())
        alone.forward(prompt)
        got = []
        for tokens in own:
            many.gpu.write(many.next, tokens)
            many.advance()
            got.append(many.gpu.download(many.all_scores, (streams, 384)))
        errors = []
        for s in sorted({0, 1, streams // 2, streams - 1}):
            alone.position = prompt_length  # the next tokens overwrite the previous stream's
            for step, token in enumerate(own[:, s].tolist()):
                want = alone.forward([token])
                errors.append(np.abs(got[step][s] - want).max() / np.abs(want).max())
        self.assertLess(max(errors), 0.15)
        self.assertLess(np.median(errors), 0.05)

    def test_prompt_read_together(self):
        self.check(prompt_length=45, streams=20, together=True)

    def test_block_shapes(self):
        for shape in SHAPES:
            with self.subTest(rows=shape.rows, columns=shape.columns):
                self.check(prompt_length=20, streams=35, together=True, shape=shape)

    def test_prompt_in_parts(self):
        for parts in PARTS[1:]:
            with self.subTest(parts=parts):
                self.check(prompt_length=45, streams=5, together=True, parts=parts)

    def test_prompt_read_by_each_stream(self):
        self.check(prompt_length=45, streams=5, together=False)

    def test_write_and_rewind(self):
        """The best token every time: all streams agree, and writing again gives the same."""
        many = Many(TinyFile(), streams=3, room=4, context=64, gpu=test_gpu())
        many.start([1, 2, 3])
        first = many.write(4, temperature=0)
        many.rewind()
        self.assertTrue((first == first[0]).all())
        self.assertTrue((first == many.write(4, temperature=0)).all())
        with self.assertRaises(ValueError):
            many.write(6)

    def test_sampling(self):
        """Tokens appear as often as softmax says."""
        gpu, streams = test_gpu(), 4000
        scores = np.array([1.0, 3.0, 2.0, 0.0] + [-50.0] * 296, np.float32)
        tokens, history = gpu.empty(streams * 4), gpu.empty(streams * 4)
        gpu.launch("steps.cu", "choose", streams, 64, 64, gpu.upload(scores), tokens, history, 300, 0,
                   gpu.upload(np.array([(0, 0, 7, 2.0)], NOW)), streams)
        seen = np.bincount(gpu.download(history, streams, np.int32), minlength=300)[:4] / streams
        self.assertLess(np.abs(seen - softmax(scores / 2)[:4]).max(), 0.03)


class BenchTest(unittest.TestCase):
    def test_cpu_engine_from_a_model_folder(self):
        """bench/many.py compares with a CPU engine that has the GPU's weights, the shared first and last matrix included."""
        tiny, index, data = TinyFile(), {}, b""
        for name, table in tiny.index.items():
            index[name] = dict(dtype="BF16", shape=table.shape, data_offsets=[len(data), len(data) + table.nbytes])
            data += table.tobytes()
        header = json.dumps(index).encode()
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "config.json").write_text(json.dumps(tiny.config | dict(tie_word_embeddings=True)))
            Path(folder, "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + data)
            cpu = cpu_engine(folder)
        rounded = lambda name: restore(quantize(tiny.table(name)))
        self.assertIs(cpu.output, cpu.embedding)
        np.testing.assert_array_equal(cpu.output, rounded("model.embed_tokens.weight"))
        np.testing.assert_array_equal(cpu.weights[1]["mlp.up_proj"], rounded("model.layers.1.mlp.up_proj.weight"))


if __name__ == "__main__":
    unittest.main()
