"""Checks and times the token-writing kernel on the card, with random weights. No model needed.

python -m bench.mat_vec           engine/kernels/mat_vec.cu, for the matrix sizes in Qwen3 0.6B and 8B
python -m bench.mat_vec --mine    your version in exercises/mat_vec.cu
"""

import argparse
from pathlib import Path

import numpy as np

from engine.four_bit import restore, to_strips
from engine.gpu import Gpu
from engine.mat_vec import mat_vec
from tests.test_prefill import random_blocks

MINE = Path(__file__).parent.parent.resolve() / "exercises/mat_vec.cu"
SIZES = (1024, 1024), (3072, 1024), (1024, 3072), (4096, 4096), (12288, 4096), (4096, 12288)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mine", action="store_true")
    mine = parser.parse_args().mine
    gpu, rng = Gpu(), np.random.default_rng(0)
    print("    rows x columns     time ms   weights read     error")
    for rows, columns in SIZES:
        blocks, x = random_blocks(rows, columns, rng), rng.standard_normal(columns).astype(np.float32)
        weights = gpu.upload(blocks if mine else to_strips(blocks))
        inputs, out = gpu.upload(x), gpu.empty(rows * 4)
        if mine:
            work = lambda: gpu.launch(MINE, "mat_vec", -(-rows // 256), 256, 0, weights, inputs, out, rows, columns)
        else:
            work = lambda: mat_vec(gpu, weights, inputs, out, rows, columns)
        work()
        want = restore(blocks) @ x
        error = np.square(gpu.download(out, rows) - want).sum() / np.square(want).sum()
        if not error < 1e-6:
            raise SystemExit(f"  {rows:6} x {columns:<6} not correct yet, error {error:.1e}")
        ms = gpu.time(work, inner=50)
        print(f"  {rows:6} x {columns:<6}{ms:13.4f}{blocks.nbytes / ms / 1e6:10.0f} GB/s{error:10.1e}")


if __name__ == "__main__":
    main()
