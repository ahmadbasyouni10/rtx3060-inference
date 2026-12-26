"""Piece 9: read llama.cpp's model files, and make one in which every matrix is Q4_K.

A .gguf file has the same three parts as a .safetensors file: a description, an index and the raw numbers. The
description holds the model's settings, so no config.json is needed.

    python -m engine.gguf models/in.gguf models/out.gguf

rewrites the matrices that are in another format. Both engines can then run exactly the same weights.
"""

import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from engine.four_bit import BLOCK, quantize, restore

SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}  # type number -> struct code
STRING, LIST = 8, 9
F32, Q4_K, Q6_K = 0, 12, 14
Q6_BLOCK = np.dtype([("low", "u1", (2, 64)), ("high", "u1", (2, 32)), ("scales", "i1", (2, 8)), ("d", "<f2")])
FORMATS = {F32: np.dtype("<f4"), Q4_K: BLOCK, Q6_K: Q6_BLOCK}

# llama.cpp's names -> the names in the original model
NAMES = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}
LAYER = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_output": "self_attn.o_proj",
         "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
         "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
         "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}


def original_name(name):
    name = name.removesuffix(".weight")
    if name.startswith("blk."):
        _, layer, part = name.split(".", 2)
        return f"model.layers.{layer}.{LAYER[part]}.weight"
    return NAMES[name] + ".weight"


def restore_six_bit(blocks):
    """Q6_K: 6 bits per weight, split into 4 low and 2 high bits, with an 8-bit scale for every 16."""
    low, high = blocks["low"].reshape(*blocks.shape, 2, 2, 32), blocks["high"][..., None, :]
    pairs = np.concatenate([low & 15, low >> 4], -2)  # [half of 128][32 weights at a time]
    q = (pairs | (high >> np.array([0, 2, 4, 6], "u1")[:, None] & 3) << 4).astype(np.float32) - 32
    scales = blocks["scales"].astype(np.float32).reshape(*blocks.shape, 16, 1)
    weights = q.reshape(*blocks.shape, 16, 16) * scales * blocks["d"].astype(np.float32)[..., None, None]
    return weights.reshape(blocks.shape[0], -1)


RESTORE = {F32: np.array, Q4_K: restore, Q6_K: restore_six_bit}


class GgufFile:
    """Offers what ModelFile offers, under the same names."""

    def __init__(self, path):
        self.bytes = np.memmap(path, np.uint8, "r")
        self.at = 0
        magic, version, tensors, settings = self.read("<4sIQQ")
        if magic != b"GGUF" or version != 3:
            raise ValueError(f"{path} is not a version 3 GGUF file")
        self.settings = {}
        for _ in range(settings):
            name = self.string()
            self.settings[name] = self.value(*self.read("<I"))
        self.settings_end = self.at
        entries = []
        for _ in range(tensors):
            name, (dimensions,) = self.string(), self.read("<I")
            shape = self.read(f"<{dimensions}Q")[::-1]  # the file lists columns first
            entries.append((name, shape, *self.read("<IQ")))
        align = self.settings.get("general.alignment", 32)
        data = -(-self.at // align) * align
        self.index = {original_name(name): (name, shape, kind, data + offset) for name, shape, kind, offset in entries}

        s = self.settings
        kind = s["general.architecture"]
        if kind != "qwen3":
            raise ValueError(f"the engine runs Qwen3, this file is {kind}")
        get = lambda n: s[f"{kind}.{n}"]
        self.config = {
            "num_hidden_layers": get("block_count"), "hidden_size": get("embedding_length"), "intermediate_size": get("feed_forward_length"),
            "num_attention_heads": get("attention.head_count"), "num_key_value_heads": get("attention.head_count_kv"),
            "head_dim": get("attention.key_length"), "rms_norm_eps": get("attention.layer_norm_rms_epsilon"),
            "rope_theta": get("rope.freq_base"), "tie_word_embeddings": "lm_head.weight" not in self.index, "vocab_size": self.index["model.embed_tokens.weight"][1][0],
        }

    def read(self, layout):
        values = struct.unpack_from(layout, self.bytes, self.at)
        self.at += struct.calcsize(layout)
        return values

    def string(self):
        (size,) = self.read("<Q")
        return self.read(f"<{size}s")[0].decode("utf-8", errors="replace")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == LIST:
            item, count = self.read("<IQ")
            return [self.value(item) for _ in range(count)]
        return self.read("<" + SIMPLE[kind])[0]

    def raw(self, name):
        """One table as stored: [row][block of 256 weights], or plain floats."""
        _, shape, kind, start = self.index[name]
        if kind not in FORMATS:
            raise ValueError(f"{name} is in format {kind}, only F32, Q4_K and Q6_K are supported")
        stored = shape if kind == F32 else (shape[0], shape[1] // 256)
        size = int(np.prod(stored)) * FORMATS[kind].itemsize
        return self.bytes[start : start + size].view(FORMATS[kind]).reshape(stored)

    def table(self, name):
        """One table as ordinary 32-bit floats."""
        return RESTORE[self.index[name][2]](self.raw(name))

    def blocks(self, name):
        """One matrix in Q4_K."""
        raw, kind = self.raw(name), self.index[name][2]
        if kind == Q4_K:
            return raw
        # A few thousand rows at a time: the largest matrix of Qwen3 8B is 2.5 GB as floats.
        with ThreadPoolExecutor(4) as pool:
            return np.concatenate(list(pool.map(lambda i: quantize(RESTORE[kind](raw[i : i + 2048])), range(0, len(raw), 2048))))


def convert(source, target):
    file = GgufFile(source)
    align = file.settings.get("general.alignment", 32)
    pad = lambda f: f.write(bytes(-f.tell() % align))
    with open(target, "wb") as out:
        out.write(file.bytes[: file.settings_end])  # the description stays the same
        offset = 0
        for name, shape, kind, _ in file.index.values():
            kind = Q4_K if len(shape) == 2 else kind
            size = int(np.prod(shape)) // 256 * BLOCK.itemsize if kind == Q4_K else int(np.prod(shape)) * 4
            text = name.encode()
            out.write(struct.pack(f"<Q{len(text)}sI{len(shape)}QIQ", len(text), text, len(shape), *shape[::-1], kind, offset))
            offset += -(-size // align) * align
        pad(out)
        changed = 0
        for name, (_, shape, kind, _) in file.index.items():
            out.write((file.blocks(name) if len(shape) == 2 else file.raw(name)).tobytes())
            pad(out)
            changed += len(shape) == 2 and kind != Q4_K
    print(f"{target}: rewrote {changed} of {len(file.index)} tables, {Path(target).stat().st_size / 1e6:,.0f} MB")


if __name__ == "__main__":
    convert(*sys.argv[1:])
