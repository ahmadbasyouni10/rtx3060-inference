"""Piece 6: the model on the GPU. Same steps as reference.py, same answers up to rounding.

All matrices are 4-bit. Reading a prompt is in prompt.py, writing one token at a time in one_token.py.
The separate steps in this file, one kernel each, are for many answers at once (many.py).
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine.attention import Attention
from engine.four_bit import to_strips
from engine.gpu import Gpu
from engine.mat_vec import mat_vec
from engine.one_token import OneToken
from engine.prefill import SUPER, multiply, round_activations
from engine.prompt import ReadPrompt

CHUNK = 512  # prompt tokens read at a time


def ceil(a, b):
    return -(-a // b)


def prepare(file, name):
    """Matrices as 4-bit strips, vectors as they are."""
    table = file.raw(name)
    return to_strips(file.blocks(name)) if table.ndim == 2 else file.table(name)


class GpuModel:
    def __init__(self, file, context=4096, gpu=None):
        c = file.config
        self.gpu = gpu = gpu or Gpu()
        self.context, self.layers, self.eps = context, c["num_hidden_layers"], float(c["rms_norm_eps"])
        self.heads, self.kv_heads, self.head = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.hidden, self.wide, self.vocabulary = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
        if self.head != 128:
            raise ValueError("the attention kernels are written for heads of 128 numbers")

        self.embedding = gpu.upload(prepare(file, "model.embed_tokens.weight"))
        self.output = self.embedding if c["tie_word_embeddings"] else gpu.upload(prepare(file, "lm_head.weight"))
        self.final_norm = gpu.upload(file.table("model.norm.weight"))
        self.weights = []
        with ThreadPoolExecutor() as pool:
            for layer in range(self.layers):
                prefix = f"model.layers.{layer}."
                names = [n for n in file.index if n.startswith(prefix)]
                tables = dict(zip((n.removeprefix(prefix).removesuffix(".weight") for n in names), pool.map(lambda n: prepare(file, n), names)))
                self.weights.append(self.place(tables))

        # The angle of every position, worked out once in high precision.
        speeds = c["rope_theta"] ** (-np.arange(0, self.head, 2) / self.head)
        angle = np.outer(np.arange(context), speeds)
        self.turns = gpu.upload(np.stack([np.cos(angle), np.sin(angle)], -1).astype(np.float32))

        self.flash = Attention(gpu, self.heads, self.kv_heads, context)
        self.cache = [gpu.empty(self.flash.cache_bytes) for _ in range(self.layers)]
        self.queries = gpu.empty(self.flash.query_bytes(CHUNK))
        heads, kv = self.heads * self.head, self.kv_heads * self.head
        widths = dict(x=self.hidden, normed=self.hidden, out=self.hidden, q=heads, k=kv, v=kv, mixed=heads, gate=self.wide, up=self.wide, gated=self.wide)
        # q, k and v follow each other, and so do gate and up. Kernels that make them all at once put a token's numbers together.
        address, self.buffer = gpu.empty(CHUNK * sum(widths.values()) * 4), {}
        for name, width in widths.items():
            self.buffer[name] = address
            address += CHUNK * width * 4
        self.rounded = gpu.empty(CHUNK // 8 * max(self.hidden, self.wide, heads) // 256 * SUPER.rounded)
        self.tokens, self.scores = gpu.empty((CHUNK + 1) * 4), gpu.empty(self.vocabulary * 4)
        self.one_token = OneToken(self)
        self.full_chunk = gpu.record(ReadPrompt(self, CHUNK).starts)
        self.clear()

    def place(self, tables):
        """Upload a layer. Matrices with the same input follow each other, so that one kernel can multiply by all of them."""
        order = [f"self_attn.{n}_proj" for n in "qkv"] + ["mlp.gate_proj", "mlp.up_proj"]
        order += [n for n in tables if n not in order]
        address, places = self.gpu.empty(sum(t.nbytes for t in tables.values())), {}
        for name in order:
            self.gpu.write(address, tables[name])
            places[name] = address
            address += tables[name].nbytes
        return places

    def clear(self):
        """Forget the conversation."""
        self.position = 0

    def step(self, name, blocks, *args, threads=256, shared=0):
        self.gpu.launch("steps.cu", name, blocks, threads, shared, *args)

    def set_input(self, x, count, width):
        """Choose the input of the next multiplies. The matrices that share an input share its rounding."""
        round_activations(self.gpu, x, self.rounded, count, width)

    def multiply(self, weights, out, count, rows, columns):
        """out = weights x the input chosen last."""
        multiply(self.gpu, weights, self.rounded, out, count, rows, columns)

    def norm(self, x, scale, out, count):
        self.step("rms_norm", count, x, scale, out, self.hidden, self.eps, shared=32)

    def attention(self, layer, count):
        w, b, start = self.weights[layer], self.buffer, self.position
        self.set_input(b["normed"], count, self.hidden)
        for n, heads in ("q", self.heads), ("k", self.kv_heads), ("v", self.kv_heads):
            self.multiply(w[f"self_attn.{n}_proj"], b[n], count, heads * self.head, self.hidden)
        turns = self.turns + start * self.head * 4  # a cosine and a sine for every two of the 128 numbers
        self.flash.store(b["q"], b["k"], b["v"], w["self_attn.q_norm"], w["self_attn.k_norm"], turns,
                         self.queries, self.cache[layer], count, start, self.eps)
        self.flash.run(self.queries, self.cache[layer], b["mixed"], count, start)
        width = self.heads * self.head
        self.set_input(b["mixed"], count, width)
        self.multiply(w["self_attn.o_proj"], b["out"], count, self.hidden, width)

    def feed_forward(self, layer, count):
        w, b = self.weights[layer], self.buffer
        self.set_input(b["normed"], count, self.hidden)
        self.multiply(w["mlp.gate_proj"], b["gate"], count, self.wide, self.hidden)
        self.multiply(w["mlp.up_proj"], b["up"], count, self.wide, self.hidden)
        self.step("apply_gate", ceil(count * self.wide, 256), b["gate"], b["up"], count * self.wide)
        self.set_input(b["gate"], count, self.wide)
        self.multiply(w["mlp.down_proj"], b["out"], count, self.hidden, self.wide)

    def run_layers(self, tokens, count):
        """From token numbers on the GPU to the last layer's vectors, in the buffer x."""
        b = self.buffer
        self.step("embed", count, self.embedding, tokens, b["x"], self.hidden)
        for layer, w in enumerate(self.weights):
            for scale, part in ("input_layernorm", self.attention), ("post_attention_layernorm", self.feed_forward):
                self.norm(b["x"], w[scale], b["normed"], count)
                part(layer, count)
                self.step("add", ceil(count * self.hidden, 256), b["x"], b["out"], count * self.hidden)

    def forward(self, tokens):
        """Read tokens and return one score per vocabulary entry for what comes next."""
        if self.position + len(tokens) > self.context:
            raise ValueError(f"the text is longer than {self.context} tokens")
        for first in range(0, len(tokens), CHUNK):
            chunk = tokens[first : first + CHUNK]
            count = len(chunk)
            self.gpu.write(self.tokens, np.array([*chunk, self.position], np.int32))
            if count == 1:
                self.one_token.run()
            elif count == CHUNK:
                self.gpu.play(self.full_chunk)
            else:
                for start in ReadPrompt(self, count).starts:
                    self.gpu.start(start)
            self.position += count
        if count > 1:
            last = self.buffer["normed"] + (count - 1) * self.hidden * 4
            mat_vec(self.gpu, self.output, last, self.scores, self.vocabulary, self.hidden)
        return self.gpu.download(self.scores, self.vocabulary)
