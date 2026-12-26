"""Piece 3: the whole model in plain numpy, on the CPU.

This is the answer key. It is slow and simple on purpose, and every GPU kernel gets checked against it.

Shapes, for Qwen3 0.6B:

    x   tokens x 1024     one row per token. The 1024 numbers describe what the model knows about it so far
    q   16 x tokens x 128   what each token is looking for, once for each of 16 attention heads
    k    8 x tokens x 128   what each token offers to the others (two q heads share one k head)
    v    8 x tokens x 128   the information handed over when q and k match
"""

import numpy as np


def rms_norm(x, scale, eps):
    """Rescale each row to a standard size so numbers don't blow up from layer to layer."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * scale


def softmax(x):
    """Turn scores into positive shares that add up to 1."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def silu(x):
    """Keep large positive numbers, push negative ones towards zero."""
    return x / (1 + np.exp(np.minimum(-x, 80)))  # the limit avoids overflow and does not change the result


class Reference:
    def __init__(self, file):
        c = file.config
        self.layers, self.heads, self.kv_heads = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.head_size, self.eps = c["head_dim"], c["rms_norm_eps"]
        self.speeds = c["rope_theta"] ** (-np.arange(0, self.head_size, 2) / self.head_size)
        self.embedding = file.table("model.embed_tokens.weight")
        # Small models score the next token with the embedding matrix itself, larger ones have a separate matrix.
        self.output = self.embedding if c["tie_word_embeddings"] else file.table("lm_head.weight")
        self.final_norm = file.table("model.norm.weight")
        prefix = "model.layers.{}."
        names = [n.removeprefix(prefix.format(0)).removesuffix(".weight") for n in file.index if n.startswith(prefix.format(0))]
        self.weights = [{n: file.table(f"{prefix.format(i)}{n}.weight") for n in names} for i in range(self.layers)]
        self.clear()

    def clear(self):
        """Forget the conversation."""
        empty = np.zeros((self.kv_heads, 0, self.head_size), np.float32)
        self.cache = [(empty, empty) for _ in range(self.layers)]  # k and v of every token so far
        self.position = 0

    def rotate(self, x):
        """RoPE: turn pairs of numbers by an angle that depends on the token's position in the text."""
        positions = np.arange(self.position, self.position + x.shape[1])
        angle = np.outer(positions, self.speeds)
        cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

    def attention(self, x, layer):
        """Each token collects information from itself and the tokens before it."""
        w, count = self.weights[layer], len(x)
        q, k, v = ((x @ w[f"self_attn.{n}_proj"].T).reshape(count, -1, self.head_size).swapaxes(0, 1) for n in "qkv")
        q = self.rotate(rms_norm(q, w["self_attn.q_norm"], self.eps))
        k = self.rotate(rms_norm(k, w["self_attn.k_norm"], self.eps))

        # The KV cache: keep k and v of old tokens, so a new token does not recompute them.
        old_k, old_v = self.cache[layer]
        k, v = np.concatenate([old_k, k], axis=1), np.concatenate([old_v, v], axis=1)
        self.cache[layer] = k, v

        share = self.heads // self.kv_heads
        k, v = np.repeat(k, share, axis=0), np.repeat(v, share, axis=0)
        scores = q @ k.swapaxes(1, 2) / np.float32(np.sqrt(self.head_size))
        future = np.triu(np.ones((count, k.shape[1]), bool), self.position + 1)
        scores[:, future] = -np.inf  # a token may not look at tokens that come after it
        mixed = softmax(scores) @ v
        return mixed.swapaxes(0, 1).reshape(count, -1) @ w["self_attn.o_proj"].T

    def feed_forward(self, x, layer):
        """Each token is processed on its own: widen to 3072 numbers, switch some off, shrink back."""
        w = self.weights[layer]
        return (silu(x @ w["mlp.gate_proj"].T) * (x @ w["mlp.up_proj"].T)) @ w["mlp.down_proj"].T

    def forward(self, tokens):
        """Read tokens and return one score per vocabulary entry for what comes next."""
        x = self.embedding[tokens]
        for layer in range(self.layers):
            w = self.weights[layer]
            x = x + self.attention(rms_norm(x, w["input_layernorm"], self.eps), layer)
            x = x + self.feed_forward(rms_norm(x, w["post_attention_layernorm"], self.eps), layer)
        self.position += len(tokens)
        return self.output @ rms_norm(x[-1], self.final_norm, self.eps)
