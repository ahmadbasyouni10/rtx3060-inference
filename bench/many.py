"""Many answers to one prompt on the RTX 3060: are they right, and how fast?

python -m bench.many                       answers, then speed. Needs about 6 GB of free memory on the card
python -m bench.many --parts --blocks      also where the time of one step goes, and other block sizes
python -m bench.many --speed --model file.gguf    only speed, for llama.cpp's model files
"""

import argparse
import collections
import statistics
import time

import numpy as np

from engine.four_bit import FourBitFile
from engine.gpu import check
from engine.many import Many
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

    # Always the best token: every stream has to write the same text, whichever way the prompt is read.
    many.rewind()
    together = many.write(WRITE, temperature=0)
    many.rewind()
    many.together = False
    apart = many.write(WRITE, temperature=0)
    print(f"\n  all 128 streams equal at temperature 0: {(together == together[0]).all()}")
    print(f"  same tokens when every stream reads the prompt itself: {(together == apart).mean():.1%}")

    # Feed that answer to the CPU engine and to all streams, and compare the scores of stream 0 at every step.
    cpu, text = Reference(open_model(path) if path.endswith(".gguf") else FourBitFile(path)), together[0][:48].tolist()
    cpu.forward(prompt)
    many.start(prompt, 128)
    same, correlations = 0, []
    for token in text:
        many.gpu.write(many.next, np.full(128, token, np.int32))
        many.advance(many.next)
        a, b = many.gpu.download(many.all_scores, many.vocabulary), cpu.forward([token])
        same += int(a.argmax() == b.argmax())
        correlations.append(np.corrcoef(a, b)[0, 1])
    print(f"  against the CPU engine over {len(text)} tokens: same top token {same} times, lowest correlation {min(correlations):.4f}")


def rate(many, prompt, streams, together, repeats=3):
    """Tokens per second over all streams. Sampling is included, reading the prompt is not."""
    many.start(prompt, streams, together)
    many.write(4)
    times = []
    for seed in range(repeats):
        many.rewind()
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
    print("\nBlock size of attention_shared, 2048-token prompt, 128 streams")
    for many.warps in 4, 8, 16:
        print(f"  {many.warps:2} warps {rate(many, tokens[:2048], 128, True):8.0f} tokens/s")
    many.warps = 8


def parts(many, tokens):
    """Waits after every kernel, which adds overhead. Read these as shares."""
    launch, wait = many.gpu.launch, lambda: check(many.gpu.cu.cuCtxSynchronize)
    for together in True, False:
        many.start(tokens[:2048], 128, together)
        many.write(WRITE // 2)
        spent, calls = collections.Counter(), collections.Counter()

        def timed(file, name, *args):
            start = time.perf_counter()
            launch(file, name, *args)
            wait()
            spent[name] += time.perf_counter() - start
            calls[name] += 1

        start = time.perf_counter()
        many.advance(many.next)
        queued = time.perf_counter() - start
        wait()
        whole = time.perf_counter() - start
        many.gpu.launch = timed
        many.advance(many.next)
        many.choose(1, 0.7, 0)
        many.gpu.launch = launch
        print(f"\n  one step, 128 streams, 2048-token prompt read {'together' if together else 'by each stream'}: {whole * 1e3:.2f} ms")
        print(f"  the CPU took {queued * 1e3:.2f} ms to queue it. With a wait after each of {sum(calls.values())} kernels: {sum(spent.values()) * 1e3:.2f} ms")
        for name, seconds in spent.most_common():
            print(f"    {name:18}{calls[name]:4} x {seconds * 1e3:9.2f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", action="store_true")
    parser.add_argument("--blocks", action="store_true")
    parser.add_argument("--speed", action="store_true", help="skip the comparison with the CPU")
    parser.add_argument("--model", default=DEFAULT, help="a model folder or a .gguf file")
    args = parser.parse_args()
    many = Many(open_model(args.model), streams=256, room=WRITE, context=4096 + WRITE)
    if not args.speed:
        answers(many, Tokenizer(DEFAULT), args.model)
    tokens = np.random.default_rng(0).integers(0, 150000, 4096).tolist()  # speed does not depend on the words
    if args.parts:
        parts(many, tokens)
    if args.blocks:
        blocks(many, tokens)
    speed(many, tokens)


if __name__ == "__main__":
    main()
