"""Checks the GPU engine against the CPU engine, then measures its speed.

python measure.py                              answers, then speed
python measure.py --parts                      also where the time goes, kernel by kernel
python measure.py --speed --model file.gguf    only speed, for a model that is too large for the CPU engine
"""

import argparse
import collections
import statistics
import time

import numpy as np

from engine.four_bit import FourBitFile, restore
from engine.gpu import check
from engine.gpu_model import GpuModel
from engine.reference import Reference
from engine.tokenizer import Tokenizer, chat_prompt
from generate import DEFAULT, open_model

QUESTIONS = "What is a GPU?", "Write a Python function that reverses a string.", "ما هي عاصمة مصر؟"


def compare(gpu, tokenizer, path):
    """The GPU also rounds activations to 8 bits, so the scores are close and not equal. A near-tie can come out differently."""
    if path.endswith(".gguf"):
        cpu = Reference(open_model(path))
    else:  # FourBitFile leaves the embedding as it is, but the GPU has that in 4 bits too
        cpu, embedding = Reference(FourBitFile(path)), "model.embed_tokens.weight"
        cpu.embedding = cpu.output = restore(open_model(path).blocks(embedding))
    for question in QUESTIONS:
        tokens = tokenizer.encode(chat_prompt(question))
        gpu.clear(), cpu.clear()
        a, b = gpu.forward(tokens), cpu.forward(tokens)
        ours, theirs = int(a.argmax()), int(b.argmax())
        top = "same next token" if ours == theirs else (
            f"GPU {tokenizer.decode([ours])!r}, CPU {tokenizer.decode([theirs])!r}, which the CPU scores {b[theirs] - b[ours]:.2f} higher")
        print(f"  correlation {np.corrcoef(a, b)[0, 1]:.5f}   {question}   {top}")


def seconds(work, repeats=5):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        work()  # forward() ends by copying the scores back, so the GPU has finished
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def speed(gpu, tokens):
    """The same three numbers that llama-bench prints with -p 512,2048 -n 128. Each starts from an empty text."""
    def read(size):
        gpu.clear()
        gpu.forward(tokens[:size])

    def write():
        gpu.clear()
        for token in tokens[:128]:
            gpu.forward([token])

    print()
    for name, count, work in ("read 512", 512, lambda: read(512)), ("read 2048", 2048, lambda: read(2048)), ("write 128", 128, write):
        work()
        print(f"  {name:10}{count / seconds(work):10.1f} tokens/s")


def parts(gpu, tokens):
    """Waits after every kernel. That adds overhead, so read these as shares and not as the real total."""
    start, play, spent = gpu.gpu.start, gpu.gpu.play, collections.Counter()

    def timed(kernel):
        begin = time.perf_counter()
        start(kernel)
        check(gpu.gpu.cu.cuCtxSynchronize)
        spent[kernel.name] += time.perf_counter() - begin

    for title, before, now in ("reading 512 tokens", 0, 512), ("writing 1 token after 512", 512, 1), ("reading 512 tokens after 1536", 1536, 512):
        gpu.clear()
        if before:
            gpu.forward(tokens[:before])
        spent.clear()
        gpu.gpu.start, gpu.gpu.play = timed, lambda recording: [timed(kernel) for kernel in recording.starts]
        gpu.forward(tokens[before : before + now])
        gpu.gpu.start, gpu.gpu.play = start, play
        print(f"\n  {title}: {sum(spent.values()) * 1e3:.1f} ms with a wait after every kernel")
        for name, time_spent in spent.most_common():
            print(f"    {name:18}{time_spent * 1e3:8.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", action="store_true")
    parser.add_argument("--speed", action="store_true", help="skip the comparison with the CPU")
    parser.add_argument("--model", default=DEFAULT, help="a model folder or a .gguf file")
    args = parser.parse_args()
    gpu = GpuModel(open_model(args.model))
    if not args.speed:
        print("Next-token scores, GPU against CPU, same 4-bit weights")
        compare(gpu, Tokenizer(DEFAULT), args.model)
    tokens = np.random.default_rng(0).integers(0, 150000, 4096).tolist()  # speed does not depend on the words
    speed(gpu, tokens)
    if args.parts:
        parts(gpu, tokens)


if __name__ == "__main__":
    main()
