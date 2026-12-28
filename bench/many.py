"""Many answers to one prompt on the RTX 3060: are they right, and how fast?

python -m bench.many                       answers, then speed. Needs about 6 GB of free memory on the card
python -m bench.many --parts --blocks      also where the time of one step goes, and other block sizes
python -m bench.many --shapes --split      the time of each multiply for each shape of block, and of attention over the prompt in parts
python -m bench.many --speed --model file.gguf    only speed, for llama.cpp's model files
"""

import argparse
import collections
import statistics
import time

import numpy as np

from engine.four_bit import FourBitFile, restore
from engine.gpu import check
from engine.many import PARTS, Many
from engine.prefill import SHAPES, multiply_few
from engine.reference import Reference
from engine.tokenizer import Tokenizer, chat_prompt
from generate import DEFAULT, END, open_model

QUESTION = "Write one sentence about the sea."
WRITE = 128  # tokens per answer, the same as in the llama.cpp run


def answers(many, tokenizer, path):
    prompt = tokenizer.encode(chat_prompt(QUESTION))
    print(f"The first answers of 128 to: {QUESTION}")
    many.start(prompt, 128)
    for tokens in many.write(WRITE, temperature=0.7, seed=1)[:3].tolist():
        end = next((i for i, t in enumerate(tokens) if t in END), len(tokens))
        print("  -", " ".join(tokenizer.decode(tokens[:end]).split())[:300])

    # Every stream now reads the same text, the one that stream 0 writes when it always takes the best token. The scores are
    # compared at each step and not the texts: after one near-tie that falls the other way, two texts have nothing in common.
    text = many.write(WRITE, temperature=0)[0].tolist()
    together, apart = (scores_along(many, prompt, text, way) for way in (True, False))
    compare(tokenizer, "prompt read together against read by each stream", together, apart)
    cpu = cpu_engine(path)
    cpu.forward(prompt)
    compare(tokenizer, "GPU against the CPU engine", together, [cpu.forward([token]) for token in text[:48]])


def cpu_engine(path):
    """The CPU engine with the same 4-bit weights as the GPU."""
    if path.endswith(".gguf"):
        return Reference(open_model(path))
    cpu = Reference(FourBitFile(path))
    if cpu.output is cpu.embedding:  # FourBitFile leaves this matrix in 16 bits, the GPU has it in 4
        cpu.embedding = cpu.output = restore(open_model(path).blocks("model.embed_tokens.weight"))
    return cpu


def scores_along(many, prompt, text, together):
    """All streams read `text`. Returns stream 0's scores after each token, and stops if another stream has different ones."""
    many.start(prompt, 128, together)
    rows = []
    for token in text:
        many.gpu.write(many.next, np.full(128, token, np.int32))
        many.advance()
        rows.append(many.gpu.download(many.all_scores, many.vocabulary))
    everything = many.gpu.download(many.all_scores, (128, many.vocabulary))
    if not (everything == everything[0]).all():
        raise SystemExit("wrong result: streams that read the same text have different scores")
    return rows


def compare(tokenizer, title, ours, theirs):
    """8-bit rounding turns tiny differences into small ones, so near-ties can fall either way. A large gap would be a bug."""
    pairs = list(zip(ours, theirs))
    correlations = [np.corrcoef(a, b)[0, 1] for a, b in pairs]
    print(f"\n  {title}, {len(pairs)} tokens: correlation {min(correlations):.4f} or more, median {np.median(correlations):.4f}")
    for step, (a, b) in enumerate(pairs):
        x, y = int(a.argmax()), int(b.argmax())
        if x != y:
            print(f"    token {step}: {tokenizer.decode([x])!r} leads by {a[x] - a[y]:.2f}, or {tokenizer.decode([y])!r} by {b[y] - b[x]:.2f}")


def rate(many, prompt, streams, together, repeats=3):
    """Tokens per second over all streams. Sampling is included, reading the prompt is not."""
    many.start(prompt, streams, together)
    many.write(4)
    times = []
    for seed in range(repeats):
        start = time.perf_counter()
        many.write(WRITE, seed=seed)  # ends with a download, so the GPU has finished
        times.append(time.perf_counter() - start)
    return streams * WRITE / statistics.median(times)


def speed(many, tokens):
    print(f"\nTokens per second over all streams, {WRITE} tokens each, sampled at temperature 0.7")
    print("  prompt  streams   prompt read together   prompt read by each stream   ratio")
    for size in 512, 2048, 4096:
        for streams in 32, 128, 256:
            together, apart = (rate(many, tokens[:size], streams, way) for way in (True, False))
            print(f"  {size:6} {streams:8} {together:22.0f} {apart:28.0f} {together / apart:7.1f}", flush=True)


def blocks(many, tokens):
    usual = many.warps
    for size, streams in (2048, 128), (4096, 256):
        print(f"\nBlock size of attention_shared, {size}-token prompt, {streams} streams")
        for many.warps in 4, 8, 16:
            print(f"  {many.warps:2} warps {rate(many, tokens[:size], streams, True):8.0f} tokens/s")
    many.warps = usual


def shapes(many):
    """Each matrix of one layer and the output matrix, for few and many streams. The engine takes the shape with the lowest cost()."""
    w, b, gpu, attention = many.weights[0], many.buffer, many.gpu, many.heads * many.head
    matrices = [("q, k, v", w["self_attn.q_proj"], attention + 2 * many.kv_heads * many.head, many.hidden),
                ("o", w["self_attn.o_proj"], many.hidden, attention), ("gate, up", w["mlp.gate_proj"], 2 * many.wide, many.hidden),
                ("down", w["mlp.down_proj"], many.hidden, many.wide), ("output", many.output, many.vocabulary, many.hidden)]
    print("\nMicroseconds per multiply, by rows x columns of one block. * is the engine's choice")
    print("  matrix     streams " + "".join(f"{f'{s.rows}x{s.columns}':>10}" for s in SHAPES))
    for name, weights, rows, columns in matrices:
        for streams in 32, 64, 128, 256:
            choice = min(SHAPES, key=lambda s: s.cost(streams, rows))
            out = many.all_scores if rows == many.vocabulary else b["q"]
            line = ""
            for shape in SHAPES:
                time_ = gpu.time(lambda: multiply_few(gpu, weights, many.rounded, out, streams, rows, columns, shape))
                line += f"{time_ * 1e3:9.0f}{'*' if shape is choice else ' '}"
            print(f"  {name:10} {streams:7} {line}", flush=True)


def split(many, tokens):
    """Attention of all streams over the prompt, cut into parts that are read at the same time."""
    print("\nMicroseconds per layer for attention over the prompt, by number of parts. * is the engine's choice")
    print("  prompt  streams " + "".join(f"{p:>8} " for p in PARTS))
    for size in 512, 2048, 4096:
        for streams in 32, 64, 128, 256:
            many.start(tokens[:size], streams)
            choice, line = many.best_parts(streams, size), ""
            for p in PARTS:
                kernels = [many.gpu.prepare(*k) for k in many.read_prompt(0, streams, p)]
                time_ = many.gpu.time(lambda: [many.gpu.start(k) for k in kernels])
                line += f"{time_ * 1e3:8.0f}{'*' if p == choice else ' '}"
            print(f"  {size:6} {streams:8} {line}", flush=True)


def parts(many, tokens):
    """One step as it runs, then its kernels one by one with a wait after each. The waits add time, so read those as shares."""
    gpu, wait = many.gpu, lambda: check(many.gpu.cu.cuCtxSynchronize)
    for streams in 32, 128:
        many.start(tokens[:2048], streams)
        many.write(WRITE // 2)
        kernels = many.recording.starts
        start = time.perf_counter()
        for _ in range(32):
            many.advance()
        queued = time.perf_counter() - start
        wait()
        whole = time.perf_counter() - start
        spent, calls = collections.Counter(), collections.Counter()
        for kernel in kernels:
            start = time.perf_counter()
            gpu.start(kernel)
            wait()
            spent[kernel.name] += time.perf_counter() - start
            calls[kernel.name] += 1
        print(f"\n  one step, {streams} streams, 2048-token prompt: {whole / 32 * 1e3:.2f} ms, of which the CPU was busy {queued / 32 * 1e3:.2f} ms")
        print(f"  with a wait after each of {len(kernels)} kernels: {sum(spent.values()) * 1e3:.2f} ms")
        for name, seconds in spent.most_common():
            print(f"    {name:18}{calls[name]:4} x {seconds * 1e3:9.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", action="store_true")
    parser.add_argument("--blocks", action="store_true")
    parser.add_argument("--shapes", action="store_true")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--speed", action="store_true", help="skip the comparison with the CPU")
    parser.add_argument("--model", default=DEFAULT, help="a model folder or a .gguf file")
    args = parser.parse_args()
    many = Many(open_model(args.model), streams=256, room=WRITE, context=4096 + WRITE)
    if not args.speed:
        answers(many, Tokenizer(DEFAULT), args.model)
    tokens = np.random.default_rng(0).integers(0, 150000, 4096).tolist()  # speed does not depend on the words
    if args.shapes:
        shapes(many)
    if args.split:
        split(many, tokens)
    if args.parts:
        parts(many, tokens)
    if args.blocks:
        blocks(many, tokens)
    speed(many, tokens)


if __name__ == "__main__":
    main()
