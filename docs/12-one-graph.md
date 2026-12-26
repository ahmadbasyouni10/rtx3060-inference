# Piece 12: one call per token

**Code:** `record` and `play` in `engine/gpu.py`, `engine/one_token.py`. **Run:** `python -m bench.starts` (needs the RTX 3060)

Not timed on the card yet.

## The problem

Piece 11 measured that starting a kernel costs about 7 µs on this PC, even if it does nothing. About 5 µs of that is the CPU inside the driver. One token of Qwen3 0.6B needs 227 starts, so 1.6 of its 2.8 ms.

But the driver hears the same 227 requests for every token.

## The idea

A **CUDA graph** is a list of kernels that the driver checks and translates once. After that, one call (`cuGraphLaunch`) queues all of them.

The catch is that a graph contains the arguments too, and two kernels per layer need the token's position, which changes. CUDA can update the arguments of a graph, but that would be 56 extra calls per token. So those kernels no longer get the position as an argument. They read it from GPU memory, from the same small buffer that already holds the token's number.

Writing a token is now three calls: copy two numbers to the GPU, play the graph, copy the scores back.

## How the code works

- **`Gpu.record(starts)`** takes the prepared kernels of piece 11 and makes each one a node that waits for the one before.
- **`Gpu.play(recording)`** is the one call.
- **`store_one`** reads `now[1]`, the position, and finds its angles in the table itself.
- **`attention_now`** is `attention_one` with the position from memory. Both use the same function.
- `measure.py --parts` starts the kernels of a recording one by one, because a graph can't be timed inside. So its total does not show what this piece gains. `--speed` does.

## What to expect

This can only remove the cost of starting kernels, not the time to read weights. That leaves at best 1.1 ms per token for the 0.6B model and 13.6 ms for the 8B. llama.cpp takes 2.5 and 14.7 ms. How close this gets depends on what a kernel inside a graph still costs, and `bench.starts` now measures that as well.

## Commands I ran

```
$ python -m unittest tests.test_one_token tests.test_gpu_model tests.test_attention tests.test_mat_vec tests.test_prefill tests.test_many tests.test_gguf
OK
```

These ran on the emulator, which has no graphs: it runs the recorded kernels in order. So the tests cover the changed kernels, and that a list prepared once gives the right answer for every token.

For `record` and `play` I ran the real Python bindings against a small stand-in for the driver that prints what it receives. Kernels, sizes, arguments and order arrived correctly.

**Not done yet:** the 3060. These are the commands for it:

```
REAL_GPU=1 python -m unittest tests.test_one_token tests.test_gpu_model
python -m bench.starts
python measure.py --speed --model qwen3-0.6b-q4k.gguf
```
