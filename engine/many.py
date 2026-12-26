"""Piece 10: many answers to one prompt, all written at the same time.

One pass over the weights serves every answer (a "stream"), and one read of the prompt's cache serves 64 of them. The chosen
tokens stay on the GPU, and all kernels of a step are recorded as one graph, so the CPU makes one call per step.

    many = Many(open_model("models/Qwen3-0.6B"), streams=128, room=256)
    many.start(prompt)
    answers = many.write(256, temperature=0.7)       # [stream][token]
"""

import numpy as np

from engine.attention import CACHE_STRIP, STRIP
from engine.gpu_model import CHUNK, GpuModel, ceil
from engine.prefill import multiply_few, padded, round_activations
from engine.prompt import ReadPrompt

# What the kernels read from GPU memory, because it changes and the arguments of a recorded kernel can't. `Now` in common.h.
NOW = np.dtype([("prompt", "i4"), ("length", "i4"), ("seed", "i4"), ("temperature", "f4")])


class Step(ReadPrompt):
    """The kernels that let every stream read its token and choose the next one."""

    def __init__(self, many, streams, together):
        self.m, self.gpu, self.count, self.together, self.starts = many, many.gpu, streams, together, []
        self.layers(many.next)
        self.times(many.output, many.buffer["normed"], many.all_scores, many.vocabulary, many.hidden)
        self.launch("steps.cu", "next_token", 1, 32, 0, many.now)
        self.launch(*many.choose(many.all_scores, many.vocabulary, streams))

    def times(self, weights, vector, result, rows, columns):
        round_activations(self, vector, self.m.rounded, self.count, columns)
        multiply_few(self, weights, self.m.rounded, result, self.count, rows, columns, self.m.shape)

    def attention(self, layer, qkv, mixed):
        m, flash, kv, count = self.m, self.m.flash, self.m.kv_heads, self.count
        w, prompt, own = m.weights[layer], m.cache[layer], m.own[layer]
        self.launch("attention.cu", "store_streams", ceil(count * (m.heads + 2 * kv), 8), 256, 0, qkv, w["self_attn.q_norm"],
                    w["self_attn.k_norm"], m.turns, m.queries, own, m.now, count, kv, flash.share, m.own_strips, m.eps)
        self.launch("attention.cu", "attention_own", count * kv, 128, 10368, m.queries, prompt, own, mixed, m.state, count, kv, flash.share,
                    flash.strips, m.own_strips, m.now, int(not self.together))
        if self.together:
            blocks = kv * ceil(ceil(count, STRIP) * flash.share, m.warps)
            self.launch("attention.cu", "attention_shared", blocks, 32 * m.warps, 24576 + 4096 * m.warps, m.queries, prompt, mixed, m.state,
                        count, kv, flash.share, flash.strips, m.now)


class Many(GpuModel):
    def __init__(self, file, streams, room, context=4096, gpu=None):
        """`streams` and `room` are the most answers, and the most tokens per answer, that start() may ask for."""
        if not 2 <= streams <= CHUNK:
            raise ValueError(f"streams must be between 2 and {CHUNK}")
        super().__init__(file, context, gpu)
        gpu, self.most, self.room, self.own_strips = self.gpu, streams, room, ceil(room, STRIP)
        self.own = [gpu.empty(streams * self.kv_heads * self.own_strips * CACHE_STRIP) for _ in range(self.layers)]
        self.state = gpu.empty(streams * self.heads * 8)
        self.all_scores = gpu.empty(padded(streams) * self.vocabulary * 4)
        self.next, self.now, self.history = gpu.empty(streams * 4), gpu.empty(NOW.itemsize), gpu.empty(streams * (room + 1) * 4)
        self.warps = 4  # per block of attention_shared: 4, 8 or 16. Larger blocks read the prompt fewer times but fill the card worse
        self.shape = None  # of the blocks of the multiplies, from prefill.SHAPES. None takes the best by calculation
        self.recordings = {}

    def start(self, prompt, streams=None, together=True):
        """Read the prompt once. together=False is the baseline: every stream reads the prompt's cache for itself."""
        streams = streams or self.most
        if not 2 <= streams <= self.most:
            raise ValueError(f"streams must be between 2 and {self.most}")
        if len(prompt) + self.room > self.context:
            raise ValueError(f"prompt and answer are longer than {self.context} tokens")
        self.clear()
        self.forward(prompt)
        self.streams = streams
        key = streams, together, self.warps, self.shape
        if key not in self.recordings:
            self.recordings[key] = self.gpu.record(Step(self, streams, together).starts)
        self.recording = self.recordings[key]
        self.rewind()

    def rewind(self, temperature=0.0, seed=0):
        """Back to the end of the prompt, to write other answers to it."""
        self.length = 0
        self.gpu.write(self.now, np.array([(self.position, 0, seed & 0x7FFFFFFF, temperature)], NOW))

    def advance(self):
        """Every stream reads its token in `next` and chooses another. Leaves one row of scores per stream in all_scores."""
        if self.length >= self.room:
            raise ValueError(f"the answers are longer than {self.room} tokens")
        self.gpu.play(self.recording)
        self.length += 1

    def choose(self, scores, stride, streams):
        """A kernel start that draws a token per stream from its row of scores. With stride 0 all have the same row."""
        return "steps.cu", "choose", streams, 256, 64, scores, self.next, self.history, self.vocabulary, stride, self.now, streams

    def write(self, count, temperature=0.7, seed=0):
        """Write `count` tokens per stream. Streams that finish early keep going, so cut each answer at its end token."""
        if count > self.room + 1:
            raise ValueError(f"the answers are longer than {self.room} tokens")
        self.rewind(temperature, seed)
        self.gpu.launch(*self.choose(self.scores, 0, self.streams))
        for _ in range(1, count):
            self.advance()
        return self.gpu.download(self.history, (count, self.streams), np.int32).T
