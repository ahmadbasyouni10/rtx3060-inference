"""Piece 4: shrink each weight from 16 bits to about 4.5.

This is the Q4_K format from llama.cpp. 256 neighbouring weights in a row become one 144-byte block:

    q       a whole number from 0 to 15 for each weight
    scale   how far apart the 16 steps are, one 6-bit number for every 32 weights
    low     where the steps start, one 6-bit number for every 32 weights
    d, dmin two small floats for the whole block, which turn scale and low back into real sizes

    weight  =  d * scale * q  -  dmin * low        (close to the original, not equal)

Run `python -m engine.four_bit` to shrink one table and see the error.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine.model_file import ModelFile

BLOCK = np.dtype([("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", 12), ("qs", "u1", 128)])


def whole(x, largest):
    return np.clip(np.rint(x), 0, largest)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def fit(w):
    """Best step and start for each group of 32, so that step * q - low is close to w."""
    low = np.maximum(-w.min(-1, keepdims=True), 0)
    widest = w.max(-1, keepdims=True) + low
    best_step, best_low = widest / 15, low
    best_error = np.full_like(low, np.inf)
    # Rounding hurts large steps most, so try a few slightly smaller ones and keep whichever fits best.
    for steps in np.linspace(14.5, 19, 10, dtype=np.float32):
        q = whole(divide((w + low) * steps, widest), 15)
        # With q fixed, the best step and start are an ordinary straight-line fit.
        q_mean, w_mean = q.mean(-1, keepdims=True), w.mean(-1, keepdims=True)
        step = divide(((q - q_mean) * (w - w_mean)).sum(-1, keepdims=True), np.square(q - q_mean).sum(-1, keepdims=True))
        start = np.maximum(step * q_mean - w_mean, 0)
        error = np.square(step * q - start - w).sum(-1, keepdims=True)
        better = (error < best_error) & (step > 0)
        best_step, best_low = np.where(better, step, best_step), np.where(better, start, best_low)
        best_error = np.where(better, error, best_error)
    return best_step[..., 0], best_low[..., 0]


def quantize(table):
    rows, columns = table.shape
    if columns % 256:
        raise ValueError("rows must be a multiple of 256 long")
    w = table.reshape(rows, columns // 256, 8, 32)
    step, low = fit(w)
    blocks = np.zeros(w.shape[:2], BLOCK)
    blocks["d"], blocks["dmin"] = step.max(-1) / 63, low.max(-1) / 63
    d, dmin = (blocks[n].astype(np.float32)[..., None] for n in ("d", "dmin"))
    scale, minimum = whole(divide(step, d), 63), whole(divide(low, dmin), 63)
    # Choose q last, against the rounded scale and minimum that will really be used.
    q = whole(divide(w + (dmin * minimum)[..., None], (d * scale)[..., None]), 15).astype(np.uint8)

    q = q.reshape(*w.shape[:2], 4, 2, 32)  # two weights share a byte: 0-31 in the low half, 32-63 in the high half
    blocks["qs"] = (q[..., 0, :] | q[..., 1, :] << 4).reshape(*w.shape[:2], 128)
    s, m = scale.astype(np.uint8), minimum.astype(np.uint8)  # sixteen 6-bit numbers share 12 bytes
    blocks["scales"][..., 0:4] = s[..., :4] | s[..., 4:] >> 4 << 6  # scales 0-3, and the top 2 bits of scales 4-7
    blocks["scales"][..., 4:8] = m[..., :4] | m[..., 4:] >> 4 << 6  # the same for the minimums
    blocks["scales"][..., 8:12] = s[..., 4:] & 15 | (m[..., 4:] & 15) << 4  # the low 4 bits of both, for 4-7
    return blocks


def unpack_scales(s):
    scale = np.concatenate([s[..., :4] & 63, s[..., 8:] & 15 | s[..., :4] >> 6 << 4], -1)
    minimum = np.concatenate([s[..., 4:8] & 63, s[..., 8:] >> 4 | s[..., 4:8] >> 6 << 4], -1)
    return scale, minimum


def restore(blocks):
    scale, minimum = unpack_scales(blocks["scales"])
    pairs = blocks["qs"].reshape(*blocks.shape, 4, 32)
    q = np.stack([pairs & 15, pairs >> 4], -2).reshape(*blocks.shape, 8, 32)
    d, dmin = (blocks[n].astype(np.float32)[..., None, None] for n in ("d", "dmin"))
    return (d * scale[..., None] * q - dmin * minimum[..., None]).reshape(blocks.shape[0], -1)


# The kernels read 32 rows x 256 weights at a time, in the order its threads want them.
STRIP = np.dtype([("q", "<u4", (8, 32, 4)), ("rows", "<u4", (32, 4))])


def pack_scales(scale, minimum):
    """Sixteen 6-bit numbers in three words, in an order that takes few instructions to undo. See Scales in common.h."""
    four = lambda x: (x.astype(np.uint32) << np.arange(0, 24, 6, dtype=np.uint32)).sum(-1, dtype=np.uint32)
    last = four(minimum[..., 4:])
    first = four(scale[..., :4]), four(scale[..., 4:]), four(minimum[..., :4])
    return np.stack([word | (last >> 8 * i & 255) << 24 for i, word in enumerate(first)], -1)


def to_strips(blocks):
    """[row][block] -> [strip of 32 rows][block]. The number of rows must be a multiple of 128."""
    rows, columns = blocks.shape
    if rows % 128:
        raise ValueError("the number of rows must be a multiple of 128")
    b = blocks.reshape(-1, 32, columns).transpose(0, 2, 1)
    out = np.zeros(b.shape[:2], STRIP)
    rows = np.zeros((*b.shape, 4), "<u4")  # scales and d sit next to each other, 16 bytes per row
    rows[..., :3] = pack_scales(*unpack_scales(b["scales"]))
    rows[..., 3] = b["d"].view("<u2") | b["dmin"].view("<u2").astype(np.uint32) << 16
    out["rows"] = rows
    words = np.ascontiguousarray(b["qs"]).view("<u4").reshape(*b.shape, 4, 2, 4)  # [strip][block][row][64 weights][half][word]
    lanes = np.arange(32)
    for group, tile, half, upper in np.ndindex(4, 2, 2, 2):
        row = 16 * tile + 8 * upper + lanes // 4
        out["q"][:, :, 2 * group + tile, lanes, 2 * half + upper] = words[:, :, row, group, half, lanes % 4]
    return out


class FourBitFile(ModelFile):
    """The same model with its layer tables squeezed to 4 bits and back, to see what the rounding does."""

    def __init__(self, folder):
        super().__init__(folder)
        names = [n for n, e in self.index.items() if ".layers." in n and len(e["shape"]) == 2]
        with ThreadPoolExecutor() as pool:
            blocks = pool.map(lambda name: quantize(super(FourBitFile, self).table(name)), names)
            self.blocks = dict(zip(names, blocks))

    def table(self, name):
        return restore(self.blocks[name]) if name in self.blocks else super().table(name)


def main():
    name = "model.layers.0.mlp.up_proj.weight"
    table = ModelFile("models/Qwen3-0.6B").table(name)
    blocks = quantize(table)
    again = restore(blocks)
    print(name)
    print(f"  size    {table.size * 2:,} bytes -> {blocks.nbytes:,} bytes")
    print(f"  before  {np.round(table[0, :6], 4)}")
    print(f"  after   {np.round(again[0, :6], 4)}")
    print(f"  error   {np.square(again - table).sum() / np.square(table).sum():.2%} of the signal")


if __name__ == "__main__":
    main()
