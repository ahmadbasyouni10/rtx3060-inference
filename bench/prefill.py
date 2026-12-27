"""Checks and times the prompt-reading kernels on the card, with random weights. No model needed.

python -m bench.prefill
"""

import argparse
from pathlib import Path

import numpy as np

from engine.four_bit import restore, to_strips
from engine.gpu import Gpu, check
from engine.prefill import I2F, SUPER, multiply, round_activations
from tests.test_prefill import random_blocks

HERE = Path(__file__).parent.resolve()


def instruction_rates(gpu):
    """Billions of results per second. A tensor core instruction counts as its 2,048 multiply-adds."""
    units = check(gpu.cu.cuDeviceGetAttribute, gpu.cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, gpu.device)
    blocks, iterations, rates = units * 4, 2000, {}
    out = gpu.empty(blocks * 256 * 4)
    for name, per_thread in ("float_add", 1), ("convert", 1), ("int_mul_add", 1), ("tensor", 2048 / 32):
        ms = gpu.time(lambda: gpu.launch(HERE / "micro.cu", name, blocks, 256, 0, out, iterations, 3), repeats=5, inner=2)
        rates[name] = blocks * 256 * iterations * 32 * 8 * per_thread / ms / 1e6
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--columns", type=int, default=14336)
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()
    rows, columns, tokens = args.rows, args.columns, args.tokens
    if rows % 128 or tokens % 128 or columns % 256:
        parser.error("rows and tokens must be multiples of 128, columns of 256")

    gpu = Gpu()
    rates = instruction_rates(gpu)
    print("What the card can do, billions per second")
    for name, rate in rates.items():
        print(f"  {name:12}{rate:9.0f}")

    rng = np.random.default_rng(0)
    blocks, x = random_blocks(rows, columns, rng), rng.standard_normal((tokens, columns)).astype(np.float32)
    exact = x @ restore(blocks).T
    weights, activations, out = gpu.upload(to_strips(blocks)), gpu.upload(x), gpu.empty(tokens * rows * 4)
    rounded = gpu.empty(tokens // 8 * columns // 256 * I2F.rounded)
    print(f"\n{rows} x {columns} weights, {tokens} tokens")
    print("  kernel           total ms   multiply ms   G mul-add/s   of tensor peak     error")
    for version in I2F, SUPER:
        rounding = lambda: round_activations(gpu, activations, rounded, tokens, columns, version)
        product = lambda: multiply(gpu, weights, rounded, out, tokens, rows, columns, version)
        rounding(), product()
        error = np.square(gpu.download(out, (tokens, rows)) - exact).sum() / np.square(exact).sum()
        if not error < 5e-4:
            raise SystemExit(f"{version.multiply}: wrong result, error {error:.1e}")
        both, alone = gpu.time(lambda: (rounding(), product())), gpu.time(product)
        speed = rows * columns * tokens / both / 1e6
        print(f"  {version.multiply:15}{both:10.3f}{alone:14.3f}{speed:14.0f}{speed / rates['tensor']:17.0%}{error:10.1e}")


if __name__ == "__main__":
    main()
