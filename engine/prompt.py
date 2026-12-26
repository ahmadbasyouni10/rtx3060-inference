"""Piece 16: read up to 512 tokens of a prompt with few kernels that fill the card.

Matrices with the same input are multiplied as one, because a kernel with few blocks leaves part of the card empty in its
last round. A full piece of 512 tokens always takes the same kernels, so those are recorded as a graph. The kernels read the
position of the first token from GPU memory.
"""

from engine.prefill import multiply, round_activations


def ceil(a, b):
    return -(-a // b)


class ReadPrompt:
    def __init__(self, m, count):
        """`m` is the GpuModel. m.tokens holds `count` token numbers and then the position of the first one."""
        self.m, self.gpu, self.count, self.starts = m, m.gpu, count, []
        self.layers(m.tokens)

    def layers(self, tokens):
        """From token numbers to the normalised vectors after the last layer, in the buffer `normed`."""
        m, b, count = self.m, self.m.buffer, self.count
        x, normed, out, qkv, mixed, gate_up, gated = (b[n] for n in ("x", "normed", "out", "q", "mixed", "gate", "gated"))
        width, kv, times = m.heads * m.head, m.kv_heads, self.times

        self.launch("steps.cu", "embed", count, 256, 0, m.embedding, tokens, x, m.hidden)
        self.launch("steps.cu", "rms_norm", count, 256, 32, x, m.weights[0]["input_layernorm"], normed, m.hidden, m.eps)
        for i, w in enumerate(m.weights):
            next_scale = m.weights[i + 1]["input_layernorm"] if i + 1 < m.layers else m.final_norm
            times(w["self_attn.q_proj"], normed, qkv, width + 2 * kv * m.head, m.hidden)  # q, k and v at once
            self.attention(i, qkv, mixed)
            times(w["self_attn.o_proj"], mixed, out, m.hidden, width)
            self.add_norm(m, x, out, w["post_attention_layernorm"], normed, count)
            times(w["mlp.gate_proj"], normed, gate_up, 2 * m.wide, m.hidden)
            self.launch("steps.cu", "gate_prompt", ceil(count * m.wide, 256), 256, 0, gate_up, gated, count, m.wide)
            times(w["mlp.down_proj"], gated, out, m.hidden, m.wide)
            self.add_norm(m, x, out, next_scale, normed, count)

    def times(self, weights, vector, result, rows, columns):
        """result = weights x vector, for every token"""
        round_activations(self, vector, self.m.rounded, self.count, columns)
        multiply(self, weights, self.m.rounded, result, self.count, rows, columns)

    def attention(self, layer, qkv, mixed):
        m, flash, kv, count = self.m, self.m.flash, self.m.kv_heads, self.count
        w, cache, start = m.weights[layer], m.cache[layer], m.tokens + count * 4
        self.launch("attention.cu", "store_prompt", ceil(count * (m.heads + 2 * kv), 8), 256, 0, qkv, w["self_attn.q_norm"],
                    w["self_attn.k_norm"], m.turns, m.queries, cache, start, count, kv, flash.share, flash.strips, m.eps)
        self.launch("attention.cu", "attention_prompt", kv * ceil(ceil(count, 16) * flash.share, 16), 512, 90112, m.queries, cache, start,
                    mixed, count, kv, flash.share, flash.strips)

    def launch(self, *what):
        """Stands in for Gpu.launch, and keeps the kernel for later."""
        self.starts.append(self.gpu.prepare(*what))

    def add_norm(self, m, x, out, scale, normed, count):
        self.launch("steps.cu", "add_norm", count, 256, 32, x, out, scale, normed, m.hidden, m.eps)
