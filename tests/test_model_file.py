"""Writes a tiny model file with known numbers and reads it back. No download needed."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine.model_file import ModelFile


class ModelFileTest(unittest.TestCase):
    def open(self, dtype="BF16"):
        # 1.0, -2.0 and 0.5 as 4-byte floats are 3F800000, C0000000 and 3F000000. BF16 keeps the first half.
        numbers = struct.pack("<6H", 0, 0, 0x3F80, 0xC000, 0x3F00, 0)
        index = {
            "__metadata__": {"format": "pt"},
            "skipped": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
            "small": {"dtype": dtype, "shape": [2, 2], "data_offsets": [4, 12]},
        }
        text = json.dumps(index).encode()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        Path(folder.name, "config.json").write_text('{"num_hidden_layers": 1}')
        Path(folder.name, "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + numbers)
        return ModelFile(folder.name)

    def test_reads_rows_and_columns(self):
        np.testing.assert_array_equal(self.open().table("small"), [[1.0, -2.0], [0.5, 0.0]])

    def test_refuses_other_formats(self):
        with self.assertRaises(ValueError):
            self.open("F64").table("small")


if __name__ == "__main__":
    unittest.main()
