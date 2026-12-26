"""Tries the token-writing kernel with different numbers of warps per block, next to kernels that only read the weights.

python -m bench.tune_mat_vec
"""

import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from engine.gpu import KERNELS, Gpu, check

SHAPES = (4096, 4096), (6144, 4096), (12288, 4096), (4096, 12288), (151936, 4096), (1024, 1024), (3072, 1024)
BYTES = 9 / 16  # per weight
INTERLEAVED = "for (int sb = warp; sb < K / K_SB; sb += WARPS)"
IN_A_ROW = "for (int sb = warp * (K / K_SB) / WARPS; sb < (warp + 1) * (K / K_SB) / WARPS; ++sb)"
READ = """
#include "common.h"
extern "C" __global__ void mat_vec(const WeightStrip* weights, const float* x, float* y, int K) {
    const int words = sizeof(WeightStrip) / 16, sbs = K / K_SB;
    const uint4* w = (const uint4*)(weights + (size_t)blockIdx.x * sbs);
    u32 all = 0;
    for (int sb = threadIdx.x / 32; sb < sbs; sb += blockDim.x / 32)
#pragma unroll
        for (int i = 0; i < words / 32; ++i) {
            const uint4 v = w[(size_t)sb * words + i * 32 + threadIdx.x % 32];
            all ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    if (all == 0x12345678) y[0] = 1;  // so that the compiler can't drop the reads
}
"""


def variants():
    """Name, source and warps. Every variant is a file of its own."""
    source = (KERNELS / "mat_vec.cu").read_text()
    now = next(line for line in source.splitlines() if line.startswith("#define WARPS"))
    for warps in 2, 4, 8, 16:
        yield f"{warps:2} warps", source.replace(now, f"#define WARPS {warps}"), warps
    for warps in 4, 8:
        yield f"{warps:2} warps, each in a row", source.replace(now, f"#define WARPS {warps}").replace(INTERLEAVED, IN_A_ROW), warps
    for warps in 2, 4, 8, 16:
        yield f"{warps:2} warps, only reading", READ, warps


def speed(gpu, start, size, again):
    recording, times = gpu.record([start] * again), []

    def play():
        begin = time.perf_counter()
        gpu.play(recording)
        check(gpu.cu.cuCtxSynchronize)
        return time.perf_counter() - begin

    warm = time.perf_counter() + 0.2
    while time.perf_counter() < warm:
        play()
    times = [play() for _ in range(15)]
    return size * again / statistics.median(times) / 1e9


def main():
    gpu = Gpu()
    largest = int(max(rows * columns for rows, columns in SHAPES) * BYTES)
    weights = gpu.upload(np.random.default_rng(0).integers(0, 256, largest, np.uint8))
    x, y, squares = gpu.empty(12288 * 4), gpu.empty(151936 * 4), gpu.empty(4096)
    print("GB/s inside a graph, the start of the kernel included")
    print(" " * 24 + "".join(f"{f'{r}x{c}':>12}" for r, c in SHAPES) + "       gated")
    with tempfile.TemporaryDirectory() as folder:
        for n, (name, source, warps) in enumerate(variants()):
            path = Path(folder) / f"variant{n}.cu"
            path.write_text(source)
            line = ""
            for rows, columns in SHAPES:
                start = gpu.prepare(path, "mat_vec", rows // 32, warps * 32, warps * 128, weights, x, y, columns)
                line += f"{speed(gpu, start, rows * columns * BYTES, 8 if rows > 100000 else 60):12.0f}"
            if "reading" not in name and warps <= 8:  # both halves of the MLP, 2 x 12288 x 4096
                start = gpu.prepare(path, "norm_mat_vec_gated", 384, warps * 64, warps * 256, weights, x, squares, y, 12288, 4096, 1e-6)
                line += f"{speed(gpu, start, 2 * 12288 * 4096 * BYTES, 30):12.0f}"
            print(f"{name:24}{line}")


if __name__ == "__main__":
    main()
