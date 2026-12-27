"""Piece 1: open a model file.

A model is a set of named tables of numbers, called weights. A .safetensors file stores them like this:

    8 bytes      how long the index is
    the index    text (JSON): each table's name, shape, number format and position in the file
    the rest     the numbers themselves, one table after another

Run `python -m engine.model_file` to list what is inside.
"""

import json
import math
from pathlib import Path

import numpy as np


class ModelFile:
    def __init__(self, folder):
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text())
        path = folder / "model.safetensors"
        with open(path, "rb") as f:
            index_size = int.from_bytes(f.read(8), "little")
            self.index = json.loads(f.read(index_size))
        self.index.pop("__metadata__", None)
        # memmap does not read the file yet. The disk is only touched when a table is used.
        self.bytes = np.memmap(path, np.uint8, "r", offset=8 + index_size)

    def raw(self, name):
        """One weight table as stored: 16-bit patterns."""
        entry = self.index[name]
        if entry["dtype"] != "BF16":
            raise ValueError(f"{name} is stored as {entry['dtype']}, only BF16 is supported")
        start, end = entry["data_offsets"]
        return self.bytes[start:end].view(np.uint16).reshape(entry["shape"])

    def table(self, name):
        """One weight table as ordinary 32-bit floats."""
        # BF16 is the top 16 bits of a 32-bit float, so putting 16 zero bits underneath restores the number.
        return (self.raw(name).astype(np.uint32) << 16).view(np.float32)

    def blocks(self, name):
        """One matrix in Q4_K, see four_bit.py."""
        from engine.four_bit import quantize

        return quantize(self.table(name))


def main():
    model = ModelFile("models/Qwen3-0.6B")
    layers = model.config["num_hidden_layers"]
    print(f"{layers} layers, all with the same tables. Layer 0 and the tables outside the layers:\n")
    for name, entry in model.index.items():
        if ".layers." not in name or ".layers.0." in name:
            rows_by_columns = " x ".join(map(str, entry["shape"]))
            print(f"  {name:50} {rows_by_columns:>15}")
    total = sum(math.prod(e["shape"]) for name, e in model.index.items() if name != "lm_head.weight")
    print(f"\n{total:,} weights in total")


if __name__ == "__main__":
    main()
