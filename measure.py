"""Checks the GPU engine against the CPU engine, then measures its speed.

python measure.py            answers, then speed
python measure.py --parts    also where the time goes, kernel by kernel
"""

import argparse
import collections
import statistics
import time

import numpy as np

from engine.four_bit import FourBitFile
from engine.gpu import check
from engine.gpu_model import GpuModel
from engine.model_file import ModelFile
from engine.reference import Reference
from engine.tokenizer import Tokenizer, chat_prompt

FOLDER = "models/Qwen3-0.6B"
QUESTIONS = "What is a GPU?", "Write a Python function that reverses a string.", "ما هي عاصمة مصر؟"


def compare(gpu, tokenizer):
    """The GPU also rounds activations to 8 bits, so the scores are close and not equal."""
    cpu = Reference(FourBitFile(FOLDER))
    for question in QUESTIONS:
        tokens = tokenizer.encode(chat_prompt(question))
        gpu.clear(), cpu.clear()
        a, b = gpu.forward(tokens), cpu.forward(tokens)
        top = "same" if a.argmax() == b.argmax() else "DIFFERENT"
        print(f"  correlation {np.corrcoef(a, b)[0, 1]:.5f}   {top} next token   {question}")


def seconds(work, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()  # forward() ends by copying the scores back, so the GPU has finished
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def speed(gpu, tokens):
    print("\n  prompt     read it          then write")
    for size in 128, 512, 2048:
        def read():
            gpu.clear()
            gpu.forward(tokens[:size])

        read()
        reading = seconds(read)
        writing = seconds(lambda: gpu.forward([tokens[0]]), 20)
        print(f"  {size:5} {size / reading:9.0f} tokens/s {1 / writing:9.1f} tokens/s")


def parts(gpu, tokens):
    """Waits after every kernel. That adds overhead, so read these as shares and not as the real total."""
    launch, spent = gpu.gpu.launch, collections.Counter()

    def timed(file, name, *args):
        start = time.perf_counter()
        launch(file, name, *args)
        check(gpu.gpu.cu.cuCtxSynchronize)
        spent[name] += time.perf_counter() - start

    for title, before, now in ("reading 512 tokens", 0, 512), ("writing 1 token after 512", 512, 1), ("reading 512 tokens after 1536", 1536, 512):
        gpu.clear()
        if before:
            gpu.forward(tokens[:before])
        spent.clear()
        gpu.gpu.launch = timed
        gpu.forward(tokens[before : before + now])
        gpu.gpu.launch = launch
        print(f"\n  {title}: {sum(spent.values()) * 1e3:.1f} ms with a wait after every kernel")
        for name, time_spent in spent.most_common():
            print(f"    {name:18}{time_spent * 1e3:8.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", action="store_true")
    args = parser.parse_args()
    tokenizer, gpu = Tokenizer(FOLDER), GpuModel(ModelFile(FOLDER))
    print("Next-token scores, GPU against CPU, same 4-bit weights")
    compare(gpu, tokenizer)
    tokens = np.random.default_rng(0).integers(0, 150000, 4096).tolist()  # speed does not depend on the words
    speed(gpu, tokens)
    if args.parts:
        parts(gpu, tokens)


if __name__ == "__main__":
    main()
