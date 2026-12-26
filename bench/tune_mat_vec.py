"""How many warps should share a strip of a matrix? Tries them for every matrix of Qwen3 0.6B and 8B, with random weights.

python -m bench.tune_mat_vec
"""

import statistics
import time

import numpy as np

from engine.gpu import Gpu, check
from engine.mat_vec import size, warps

SHAPES = [
    # name, rows, columns, and 2 if a block handles a strip of both gate and up
    ("0.6B  q, k and v", 4096, 1024, 1), ("0.6B  after attention", 1024, 2048, 1), ("0.6B  gate and up", 3072, 1024, 2),
    ("0.6B  down", 1024, 3072, 1), ("0.6B  output", 151936, 1024, 1),
    ("8B    q, k and v", 6144, 4096, 1), ("8B    after attention", 4096, 4096, 1), ("8B    gate and up", 12288, 4096, 2),
    ("8B    down", 4096, 12288, 1), ("8B    output", 151936, 4096, 1),
]
CHOICES = 4, 8, 16
MEMORY = 1 << 30


def main():
    gpu = Gpu()
    some = np.random.default_rng(0).integers(0, 256, MEMORY // 8, np.uint8)
    weights = gpu.empty(MEMORY)
    for part in range(8):
        gpu.write(weights + part * len(some), some)
    x, y, squares = gpu.empty(12288 * 4), gpu.empty(151936 * 4), gpu.empty(4096)

    def prepare(rows, columns, strips, each, address):
        shape = size(rows, columns, strips, each)
        if strips == 2:
            return gpu.prepare("mat_vec.cu", "norm_mat_vec_gated", *shape, address, x, squares, y, rows, columns, 1e-6)
        return gpu.prepare("mat_vec.cu", "mat_vec", *shape, address, x, y, columns)

    def play(recording):
        begin = time.perf_counter()
        gpu.play(recording)
        check(gpu.cu.cuCtxSynchronize)
        return time.perf_counter() - begin

    print("GB/s inside a graph, the start of the kernel included. * is what the engine uses")
    print(" " * 24 + "".join(f"{f'{n} warps':>12}" for n in CHOICES))
    for name, rows, columns, strips in SHAPES:
        bytes_ = strips * rows * columns * 9 // 16
        # Different weights every time, like the layers of a model. The same small matrix again would come from the cache.
        places = [weights + i * bytes_ for i in range(min(60, MEMORY // bytes_))]
        recordings = {n: gpu.record([prepare(rows, columns, strips, n, place) for place in places]) for n in CHOICES if n * strips <= 16}
        warm = time.perf_counter() + 0.3
        while time.perf_counter() < warm:
            play(recordings[4])
        # The choices take turns, so that a disturbance hits all of them alike.
        rounds = [{n: play(recording) for n, recording in recordings.items()} for _ in range(25)]
        line = ""
        for n in recordings:
            speed = bytes_ * len(places) / statistics.median(r[n] for r in rounds) / 1e9
            line += f"{speed:11.0f}{'*' if n == warps(rows, columns) else ' '}"
        print(f"{name:24}{line}")


if __name__ == "__main__":
    main()
