"""Checks and times Flash Attention on the card against the direct way of piece 6, with random numbers. No model needed.

python -m bench.attention
"""

from pathlib import Path

import numpy as np

from engine.gpu import Gpu
from tests.test_attention import Case

DIRECT = Path(__file__).parent.resolve() / "attention_direct.cu"
MODELS = ("Qwen3 0.6B", 16, 8), ("Qwen3 8B", 32, 8)


def direct(gpu, case):
    """The same work done by attention_direct, which wants everything in float32 and in plain order."""
    q = gpu.upload(case.rotated(case.q, case.q_scale, case.past))
    k = gpu.upload(case.rotated(case.k, case.k_scale, 0).swapaxes(0, 1))
    v = gpu.upload(case.v.swapaxes(0, 1))
    out, total = gpu.empty(case.q.nbytes), case.past + case.count
    run = lambda: gpu.launch(DIRECT, "attention_direct", case.count * case.heads, 128, (4 + 128 + total) * 4,
                             q, k, v, out, case.heads, case.kv_heads, total, case.past)
    return run, lambda: gpu.download(out, case.q.shape)


def main():
    gpu = Gpu()
    print("one layer                       direct ms    flash ms    difference between the two")
    for model, heads, kv_heads in MODELS:
        for count in 512, 1:
            for total in 512, 2048, 8192:
                case = Case(gpu, heads, kv_heads, total - count, count)
                run, result = direct(gpu, case)
                run(), case.run()
                a, b = result(), case.result()
                error = np.abs(a - b).max() / np.abs(a).max()
                if not error < 5e-3:
                    raise SystemExit(f"wrong result, error {error:.1e}")
                times = [gpu.time(work, repeats=5, inner=2) for work in (run, case.run)]
                what = "reading 512" if count > 1 else "writing 1"
                print(f"{model:11}{what:>12} of {total:<5}{times[0]:10.3f}{times[1]:12.3f}{error:15.1e}")
                gpu.reset()


if __name__ == "__main__":
    main()
