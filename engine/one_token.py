"""Pieces 11 to 13: write one token with as few kernels and calls to the driver as possible.

Starting a kernel costs time whatever the kernel does, and between two large kernels the card's memory is idle. So here a
layer is only five kernels, and the driver gets the whole list once, as a graph. After that one call starts all of it.
Nothing in the list may change, so the kernels read the token's number and position from GPU memory.
"""

from engine.mat_vec import size


class OneToken:
    def __init__(self, m):
        """`m` is the GpuModel. The token's number and position are in m.tokens, and its scores end up in m.scores."""
        self.gpu, self.starts, self.m = m.gpu, [], m
        b, flash = m.buffer, m.flash
        qkv, mixed, gate, width = b["q"], b["mixed"], b["gate"], m.heads * m.head
        # What the kernels pass on: the vector itself, the vector times the scale of the next norm, and its sums of squares.
        self.x, self.scaled, self.squares = b["x"], b["normed"], m.gpu.empty(m.hidden // 32 * 4)

        self.add("steps.cu", "embed_one", 1, 256, 0, m.embedding, m.tokens, self.x, m.weights[0]["input_layernorm"], self.scaled,
                 self.squares, m.hidden)
        for i, (w, cache) in enumerate(zip(m.weights, m.cache)):
            next_scale = m.weights[i + 1]["input_layernorm"] if i + 1 < m.layers else m.final_norm
            self.norm_multiply(w["self_attn.q_proj"], qkv, width + 2 * m.kv_heads * m.head)  # q, k and v at once
            self.add("attention.cu", "attention_step", m.kv_heads, 512, 35328, qkv, w["self_attn.q_norm"], w["self_attn.k_norm"], m.turns,
                     m.queries, cache, m.tokens, mixed, m.kv_heads, flash.share, flash.strips, m.eps)
            self.multiply_add(w["self_attn.o_proj"], mixed, width, w["post_attention_layernorm"])
            self.add("mat_vec.cu", "norm_mat_vec_gated", *size(m.wide, m.hidden, 2), w["mlp.gate_proj"], self.scaled, self.squares, gate,
                     m.wide, m.hidden, m.eps)
            self.multiply_add(w["mlp.down_proj"], gate, m.wide, next_scale)
        self.norm_multiply(m.output, m.scores, m.vocabulary)
        self.recording = self.gpu.record(self.starts)

    def add(self, *what):
        self.starts.append(self.gpu.prepare(*what))

    def norm_multiply(self, weights, out, rows):
        """out = weights x norm(x)"""
        self.add("mat_vec.cu", "norm_mat_vec", *size(rows, self.m.hidden), weights, self.scaled, self.squares, out, self.m.hidden, self.m.eps)

    def multiply_add(self, weights, vector, columns, next_scale):
        """x = x + weights x vector"""
        self.add("mat_vec.cu", "mat_vec_add", *size(self.m.hidden, columns), weights, vector, self.x, next_scale, self.scaled, self.squares, columns)

    def run(self):
        self.gpu.play(self.recording)
