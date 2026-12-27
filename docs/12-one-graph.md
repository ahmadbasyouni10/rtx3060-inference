# Piece 12: one call per token

**Code:** `record` and `play` in `engine/gpu.py`, `engine/one_token.py`. **Run:** `python -m bench.starts` (needs the RTX 3060)

On the 3060, Qwen3 0.6B now writes 500 tokens per second. llama.cpp writes 402. Qwen3 8B is still behind: 63.9 against 68.5.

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

## On the 3060

`python -m bench.starts`, a kernel that does almost nothing:

| | Until the CPU is done | Until the GPU is done |
| --- | --- | --- |
| Started one by one, prepared once | 5.1 µs | 7.2 µs |
| In a graph of 227 | 0.06 µs | 1.0 µs |

`measure.py --speed` against `llama-bench`, in turns, two runs each, same files, nothing else heavy on the GPU. Tokens per second, mine in WSL and llama.cpp on Windows:

| | This engine | llama.cpp |
| --- | --- | --- |
| Qwen3 0.6B, write 128 | **501** | 402 |
| Qwen3 0.6B, read 512 | **19,299** | 17,378 |
| Qwen3 0.6B, read 2,048 | 16,137 | **16,883** |
| Qwen3 8B, write 128 | 63.9 | **68.5** |
| Qwen3 8B, read 512 | **2,745** | 2,248 |
| Qwen3 8B, read 2,048 | **2,565** | 2,170 |

The 8B model gains less because it starts only a few more kernels but has 13 times the weights to read. Pieces 13 and 14 go after its remaining gap.
