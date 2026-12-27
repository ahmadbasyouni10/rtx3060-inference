"""Ask the model something: python generate.py "What is a GPU?" """

import argparse
import time

import numpy as np

from engine.four_bit import FourBitFile
from engine.model_file import ModelFile
from engine.reference import Reference
from engine.tokenizer import Tokenizer, chat_prompt

END = {151643, 151645}  # <|endoftext|> and <|im_end|>


def generate(model, tokens, limit):
    """Yield new tokens. Always takes the highest score, so the same prompt gives the same answer."""
    scores = model.forward(tokens)  # prefill: read the whole prompt at once
    for _ in range(limit):
        token = int(np.argmax(scores))
        if token in END:
            return
        yield token
        scores = model.forward([token])  # decode: one token at a time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message")
    parser.add_argument("--limit", type=int, default=200, help="most tokens to write")
    parser.add_argument("--four-bit", action="store_true", help="use weights rounded to 4 bits")
    parser.add_argument("--gpu", action="store_true", help="run on the RTX 3060, with 4-bit weights")
    args = parser.parse_args()

    folder = "models/Qwen3-0.6B"
    tokenizer = Tokenizer(folder)
    if args.gpu:
        from engine.gpu_model import GpuModel  # needs cuda-bindings, which the CPU engine does not

        model = GpuModel(ModelFile(folder))
        model.forward([0])  # compile the kernels and wake the card up before the clock starts
        model.clear()
    else:
        model = Reference((FourBitFile if args.four_bit else ModelFile)(folder))
    prompt = tokenizer.encode(chat_prompt(args.message))
    written, shown, start, first = [], "", time.perf_counter(), None
    for token in generate(model, prompt, args.limit):
        first = first or time.perf_counter()
        written.append(token)
        text = tokenizer.decode(written)
        if not text.endswith("\ufffd"):  # wait for the rest of a half-finished character
            print(text[len(shown):], end="", flush=True)
            shown = text
    end = time.perf_counter()
    print()
    if len(written) > 1:
        print(f"\nprefill {len(prompt)} tokens in {first - start:.2f} s, decode {(len(written) - 1) / (end - first):.1f} tokens/s")


if __name__ == "__main__":
    main()
