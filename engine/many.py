"""Piece 10: many answers to one prompt, all written at the same time.

One pass over the weights serves every answer (a "stream"), and one read of the prompt's cache serves 64 of them. The chosen
tokens stay on the GPU, so inside the loop the CPU only queues kernels and never waits.

    many = Many(open_model("models/Qwen3-0.6B"), streams=128, room=256)
    many.start(prompt)
    answers = many.write(256, temperature=0.7)       # [stream][token]
"""

import numpy as np

from engine.attention import CACHE_STRIP, STRIP
from engine.gpu_model import CHUNK, GpuModel, ceil
from engine.prefill import padded


class Many(GpuModel):
    def __init__(self, file, streams, room, context=4096, gpu=None):
        """`streams` and `room` are the most answers, and the most tokens per answer, that start() may ask for."""
        if not 2 <= streams <= CHUNK:
            raise ValueError(f"streams must be between 2 and {CHUNK}")
        super().__init__(file, context, gpu)
        gpu, self.most, self.room, self.own_strips = self.gpu, streams, room, ceil(room, STRIP)
        self.own = [gpu.empty(streams * self.kv_heads * self.own_strips * CACHE_STRIP) for _ in range(self.layers)]
        self.turn = gpu.empty(streams * self.head * 4)
        self.state = gpu.empty(streams * self.heads * 8)
        self.all_scores = gpu.empty(padded(streams) * self.vocabulary * 4)
        self.next, self.history = gpu.empty(streams * 4), gpu.empty(streams * (room + 1) * 4)
        self.warps = 4  # per block of attention_shared: 4, 8 or 16. Larger blocks read the prompt fewer times but fill the card worse

    def clear(self):
        super().clear()
        self.streams = 0  # 0 while a prompt is read

    def start(self, prompt, streams=None, together=True):
        """Read the prompt once. together=False is the baseline: every stream reads the prompt's cache for itself."""
        streams = streams or self.most
        if not 2 <= streams <= self.most:
            raise ValueError(f"streams must be between 2 and {self.most}")
        if len(prompt) + self.room > self.context:
            raise ValueError(f"prompt and answer are longer than {self.context} tokens")
        self.clear()
        self.forward(prompt)
        self.prompt, self.streams, self.together = len(prompt), streams, together
        self.rewind()

    def rewind(self):
        """Back to the end of the prompt, to write other answers to it."""
        self.position, self.length = self.prompt, 0

    def attention(self, layer, count):
        if not self.streams:
            return super().attention(layer, count)
        w, b, flash, kv = self.weights[layer], self.buffer, self.flash, self.kv_heads
        prompt, own = self.cache[layer], self.own[layer]
        self.set_input(b["normed"], count, self.hidden)
        for n, heads in ("q", self.heads), ("k", kv), ("v", kv):
            self.multiply(w[f"self_attn.{n}_proj"], b[n], count, heads * self.head, self.hidden)

        flash.launch("store_queries", ceil(count * self.heads, 8), b["q"], w["self_attn.q_norm"], self.turn, self.queries,
                     count, self.heads, flash.share, self.eps)
        # To these two, the streams look like one token with count x kv heads.
        heads = count * kv
        flash.launch("store_keys", ceil(heads, 8), b["k"], w["self_attn.k_norm"], self.turn, own, 1, heads, self.own_strips, self.length, self.eps)
        flash.launch("store_values", ceil(heads, 8), b["v"], own, 1, heads, self.own_strips, self.length)

        flash.launch("attention_own", heads, self.queries, prompt, own, b["mixed"], self.state, count, kv, flash.share, flash.strips,
                     self.prompt, self.own_strips, self.length + 1, int(not self.together), threads=128, shared=10368)
        if self.together:
            blocks = kv * ceil(ceil(count, STRIP) * flash.share, self.warps)
            flash.launch("attention_shared", blocks, self.queries, prompt, b["mixed"], self.state, count, kv, flash.share, flash.strips,
                         self.prompt, threads=32 * self.warps, shared=24576 + 4096 * self.warps)
        width = self.heads * self.head
        self.set_input(b["mixed"], count, width)
        self.multiply(w["self_attn.o_proj"], b["out"], count, self.hidden, width)

    def advance(self, tokens):
        """Every stream reads its next token (int32, on the GPU). Leaves one row of scores per stream in all_scores."""
        if self.length >= self.room:
            raise ValueError(f"the answers are longer than {self.room} tokens")
        b, count = self.buffer, self.streams
        self.step("repeat_turn", count, self.turns + self.position * self.head * 4, self.turn, threads=64)
        self.run_layers(tokens, count)
        self.norm(b["x"], self.final_norm, b["normed"], count)
        self.set_input(b["normed"], count, self.hidden)
        self.multiply(self.output, self.all_scores, count, self.vocabulary, self.hidden)
        self.position += 1
        self.length += 1

    def choose(self, step, temperature, seed):
        scores, stride = (self.scores, 0) if step == 0 else (self.all_scores, self.vocabulary)
        self.step("choose", self.streams, scores, self.next, self.history + step * self.streams * 4, self.vocabulary, stride,
                  float(temperature), (seed * 1000003 + step) & 0x7FFFFFFF, shared=64)

    def write(self, count, temperature=0.7, seed=0):
        """Write `count` tokens per stream. Streams that finish early keep going, so cut each answer at its end token."""
        if count > self.room + 1:
            raise ValueError(f"the answers are longer than {self.room} tokens")
        self.choose(0, temperature, seed)
        for step in range(1, count):
            self.advance(self.next)
            self.choose(step, temperature, seed)
        return self.gpu.download(self.history, (count, self.streams), np.int32).T
