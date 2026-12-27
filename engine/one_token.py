"""Pieces 11 and 12: write one token with as few kernels and calls to the driver as possible.

Starting a kernel costs time whatever the kernel does. A small model spends more time on that than on its math. So here
several steps share a kernel, and the driver gets the whole list once, as a graph. After that one call starts all of it.
Nothing in the list may change, so the kernels read the token's number and position from GPU memory.
"""


def ceil(a, b):
    return -(-a // b)


class OneToken:
    def __init__(self, m):
        """`m` is the GpuModel. The token's number and position are in m.tokens, and its scores end up in m.scores."""
        self.gpu, self.starts = m.gpu, []
        b, flash = m.buffer, m.flash
        x, normed, out, qkv, mixed, gate = b["x"], b["normed"], b["out"], b["q"], b["mixed"], b["gate"]
        heads, kv, width = m.heads, m.kv_heads, m.heads * m.head

        self.add("steps.cu", "embed", 1, 256, 0, m.embedding, m.tokens, x, m.hidden)
        self.add("steps.cu", "rms_norm", 1, 256, 32, x, m.weights[0]["input_layernorm"], normed, m.hidden, m.eps)
        for i, w in enumerate(m.weights):
            after = m.weights[i + 1]["input_layernorm"] if i + 1 < m.layers else m.final_norm
            self.mat_vec(w["self_attn.q_proj"], normed, qkv, width + 2 * kv * m.head, m.hidden)  # q, k and v at once
            self.add("attention.cu", "store_one", ceil(heads + 2 * kv, 8), 256, 0, qkv, w["self_attn.q_norm"], w["self_attn.k_norm"],
                     m.turns, m.queries, m.cache[i], m.tokens, heads, kv, flash.strips, m.eps)
            self.add("attention.cu", "attention_now", kv, 512, 35328, m.queries, m.cache[i], m.tokens, mixed, flash.share, flash.strips)
            self.mat_vec(w["self_attn.o_proj"], mixed, out, m.hidden, width)
            self.add_norm(x, out, w["post_attention_layernorm"], normed, m)
            self.add("mat_vec.cu", "mat_vec_gated", m.wide // 32, 512, 2048, w["mlp.gate_proj"], normed, gate, m.wide, m.hidden)
            self.mat_vec(w["mlp.down_proj"], gate, out, m.hidden, m.wide)
            self.add_norm(x, out, after, normed, m)
        self.mat_vec(m.output, normed, m.scores, m.vocabulary, m.hidden)
        self.recording = self.gpu.record(self.starts)

    def add(self, *what):
        self.starts.append(self.gpu.prepare(*what))

    def mat_vec(self, weights, x, out, rows, columns):
        self.add("mat_vec.cu", "mat_vec", rows // 32, 256, 1024, weights, x, out, columns)

    def add_norm(self, x, out, scale, normed, m):
        self.add("steps.cu", "add_norm", 1, 256, 32, x, out, scale, normed, m.hidden, m.eps)

    def run(self):
        self.gpu.play(self.recording)
