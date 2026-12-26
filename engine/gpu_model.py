"""Piece 6: the model on the GPU. Same steps as reference.py, same answers up to rounding.

Weights in the layers are 4-bit. Reading a prompt multiplies by them with the kernel of piece 5, writing with piece 7's.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine.four_bit import quantize, to_strips
from engine.gpu import Gpu
from engine.mat_vec import mat_vec
from engine.prefill import SUPER, multiply, round_activations

CHUNK = 512  # prompt tokens read at a time


def ceil(a, b):
    return -(-a // b)


def prepare(table):
    return to_strips(quantize(table)) if table.ndim == 2 else table


class GpuModel:
    def __init__(self, file, context=4096, gpu=None):
        c = file.config
        self.gpu = gpu = gpu or Gpu()
        self.context, self.layers, self.eps = context, c["num_hidden_layers"], float(c["rms_norm_eps"])
        self.heads, self.kv_heads, self.head = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.hidden, self.wide, self.vocabulary = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
        if self.head != 128:
            raise ValueError("the attention kernels are written for heads of 128 numbers")

        self.embedding = gpu.upload(file.raw("model.embed_tokens.weight"))
        self.final_norm = gpu.upload(file.table("model.norm.weight"))
        self.weights = [{} for _ in range(self.layers)]
        names = [n for n in file.index if ".layers." in n]
        with ThreadPoolExecutor() as pool:
            for name, table in zip(names, pool.map(lambda n: prepare(file.table(n)), names)):
                layer, short = name.removeprefix("model.layers.").removesuffix(".weight").split(".", 1)
                self.weights[int(layer)][short] = gpu.upload(table)

        # The angle of every position, worked out once in high precision.
        speeds = c["rope_theta"] ** (-np.arange(0, self.head, 2) / self.head)
        angle = np.outer(np.arange(context), speeds)
        self.turns = gpu.upload(np.stack([np.cos(angle), np.sin(angle)], -1).astype(np.float32))

        size = self.kv_heads * context * self.head * 4
        self.cache = [(gpu.empty(size), gpu.empty(size)) for _ in range(self.layers)]
        heads, kv = self.heads * self.head, self.kv_heads * self.head
        widths = dict(x=self.hidden, normed=self.hidden, out=self.hidden, q=heads, k=kv, v=kv, mixed=heads, gate=self.wide, up=self.wide)
        self.buffer = {name: gpu.empty(CHUNK * width * 4) for name, width in widths.items()}
        self.rounded = gpu.empty(CHUNK // 8 * max(self.hidden, self.wide, heads) // 256 * SUPER.rounded)
        self.tokens, self.scores = gpu.empty(CHUNK * 4), gpu.empty(self.vocabulary * 4)
        self.clear()

    def clear(self):
        """Forget the conversation."""
        self.position = 0

    def step(self, name, blocks, *args, threads=256, shared=0):
        self.gpu.launch("steps.cu", name, blocks, threads, shared, *args)

    def set_input(self, x, count, width):
        """Choose the input of the next multiplies. The matrices that share an input share its rounding."""
        self.input = x
        if count > 1:
            round_activations(self.gpu, x, self.rounded, count, width)

    def multiply(self, weights, out, count, rows, columns):
        """out = weights x the input chosen last."""
        if count > 1:
            multiply(self.gpu, weights, self.rounded, out, count, rows, columns)
        else:
            mat_vec(self.gpu, weights, self.input, out, rows, columns)

    def norm(self, x, scale, out, count):
        self.step("rms_norm", count, x, scale, out, self.hidden, self.eps, shared=32)

    def attention(self, layer, count):
        w, b, start = self.weights[layer], self.buffer, self.position
        keys, values = self.cache[layer]
        heads, kv = self.heads, self.kv_heads
        self.set_input(b["normed"], count, self.hidden)
        for n, h in ("q", heads), ("k", kv), ("v", kv):
            self.multiply(w[f"self_attn.{n}_proj"], b[n], count, h * self.head, self.hidden)

        turns, here = self.turns + start * self.head * 4, start * self.head * 4  # both advance 128 floats per position
        self.step("norm_rotate", ceil(count * heads, 8), b["q"], w["self_attn.q_norm"], turns, b["q"], count, heads, 1, heads, self.eps)
        self.step("norm_rotate", ceil(count * kv, 8), b["k"], w["self_attn.k_norm"], turns, keys + here, count, kv, self.context, 1, self.eps)
        self.step("store_values", ceil(count * kv, 8), b["v"], values + here, count, kv, self.context)
        shared = (4 + self.head + start + count) * 4
        self.step("attention_direct", count * heads, b["q"], keys, values, b["mixed"], heads, kv, self.context, start, threads=128, shared=shared)

        self.set_input(b["mixed"], count, heads * self.head)
        self.multiply(w["self_attn.o_proj"], b["out"], count, self.hidden, heads * self.head)

    def feed_forward(self, layer, count):
        w, b = self.weights[layer], self.buffer
        self.set_input(b["normed"], count, self.hidden)
        self.multiply(w["mlp.gate_proj"], b["gate"], count, self.wide, self.hidden)
        self.multiply(w["mlp.up_proj"], b["up"], count, self.wide, self.hidden)
        self.step("apply_gate", ceil(count * self.wide, 256), b["gate"], b["up"], count * self.wide)
        self.set_input(b["gate"], count, self.wide)
        self.multiply(w["mlp.down_proj"], b["out"], count, self.hidden, self.wide)

    def forward(self, tokens):
        """Read tokens and return one score per vocabulary entry for what comes next."""
        if self.position + len(tokens) > self.context:
            raise ValueError(f"the text is longer than {self.context} tokens")
        b = self.buffer
        for first in range(0, len(tokens), CHUNK):
            chunk = np.array(tokens[first : first + CHUNK], np.int32)
            count = len(chunk)
            self.gpu.write(self.tokens, chunk)
            self.step("embed", count, self.embedding, self.tokens, b["x"], self.hidden)
            for layer, w in enumerate(self.weights):
                for scale, part in ("input_layernorm", self.attention), ("post_attention_layernorm", self.feed_forward):
                    self.norm(b["x"], w[scale], b["normed"], count)
                    part(layer, count)
                    self.step("add", ceil(count * self.hidden, 256), b["x"], b["out"], count * self.hidden)
            self.position += count
        self.norm(b["x"] + (count - 1) * self.hidden * 4, self.final_norm, b["normed"], 1)
        self.step("score", ceil(self.vocabulary, 8), self.embedding, b["normed"], self.scores, self.vocabulary, self.hidden)
        return self.gpu.download(self.scores, self.vocabulary)
