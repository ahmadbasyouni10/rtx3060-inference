# Piece 11: start fewer kernels per token

**Code:** `engine/one_token.py`, `mat_vec_gated`, `add_norm` and `store_one` in `engine/kernels/`, `Start` in `engine/gpu.py`. **Run:** `python -m bench.starts` (needs the RTX 3060)

On the 3060, Qwen3 0.6B now writes 357 tokens per second instead of 218, and Qwen3 8B 62 instead of 59.

## What the timings showed

With Qwen3 0.6B from piece 9 the engine writes 215 tokens per second, so 4.7 ms per token. llama.cpp writes 398. The weights are 0.35 GB. At 314 GB/s, reading them takes 1.1 ms. Where do the other 3.6 ms go?

`bench.mat_vec` on the 3060 points at the size of each piece of work:

| Matrix | Time | Share of 314 GB/s |
| --- | --- | --- |
| 12288 x 4096 (Qwen3 8B) | 0.095 ms | 95% |
| 4096 x 4096 | 0.036 ms | 85% |
| 1024 x 3072 (Qwen3 0.6B) | 0.011 ms | 52% |
| 1024 x 1024 | 0.008 ms | 23% |

The kernel is close to the limit on large matrices and far from it on small ones, so something costs the same whatever the size. `bench.starts` times a kernel that does almost nothing, 500 in a row:

| | Until the CPU is done | Until the GPU is done |
| --- | --- | --- |
| Arguments packed each time | 7.5 µs | 8.0 µs |
| Prepared once | 5.2 µs | 7.1 µs |

**Starting a kernel costs about 7 to 8 µs here, even if it does nothing.** One token of the 0.6B model took 451 starts, which is 3.6 ms. That is the missing time.

## What changed

**Fewer kernels.** Steps that follow each other share one. Per layer it was 16 starts and is now 8:

| Before | Now |
| --- | --- |
| `mat_vec` for Q, for K, for V | one `mat_vec` |
| `store_queries`, `store_keys`, `store_values` | `store_one` |
| `attention_one` | the same |
| `mat_vec` for the output of attention | the same |
| `add`, `rms_norm` | `add_norm` |
| `mat_vec` for gate, for up, `apply_gate` | `mat_vec_gated` |
| `mat_vec` for down | the same |
| `add`, `rms_norm` of the next layer | `add_norm` |

With the first and last steps that is 227 starts per token instead of 451, and 291 for Qwen3 8B.

**Less Python per start.** The kernels and arguments are the same for every token, except for the position. `OneToken` prepares the whole list once. For each token it changes 3 numbers per layer and goes through the list.

## How the code works

- **One multiply for Q, K and V.** All three multiply the same vector. `GpuModel.place` puts their weights behind each other in memory, so to `mat_vec` they are one matrix with more rows. The results land behind each other too. The kernel did not change.
- **`mat_vec_gated`** computes `silu(gate · x) * (up · x)`. Warps 0 to 7 of a block take 32 rows of `gate`, warps 8 to 15 the same 32 rows of `up`. Both end up in the block's shared memory, so the product is made there, without a trip to VRAM.
- **`add_norm`** has each number in a register after the addition, and uses it for the norm right away.
- **`store_one`** gives each warp one head: first the queries, then the keys, then the values.

Reading a prompt still uses the separate kernels. There each kernel works on 512 tokens at a time and the fixed cost matters little.

## Commands I ran

```
$ python -m unittest tests.test_one_token
Ran 3 tests
OK

$ python -m unittest tests.test_gpu_model tests.test_mat_vec tests.test_attention tests.test_prefill tests.test_many
OK
```

These ran on the emulator. `test_one_token` compares the two math kernels with numpy, and checks that `store_one` leaves exactly the same bytes in the cache as the three kernels it replaces. `test_gpu_model` compares whole tokens with the CPU engine.

I also compiled the new kernels for the 3060. None of them moves registers to memory.

On my machine, with the driver call replaced by an empty function, Python needed 4.5 µs per start before and 0.3 µs with prepared arguments. The time inside the driver is not in those numbers.

## On the 3060

Single runs, this piece and piece 9 in turns, with nothing else heavy on the GPU. Tokens per second, from `measure.py --speed`:

| | Piece 9 | Piece 11 | llama.cpp (piece 9's race) |
| --- | --- | --- | --- |
| Qwen3 0.6B, write 128 | 218 | 357 | **398** |
| Qwen3 8B, write 128 | 59.1 | 62.2 | **67.9** |

Reading a prompt did not change, as expected: differences are under 3%.

The numbers add up. For the 0.6B model, 227 starts x 7.1 µs is 1.6 ms, plus 1.1 ms to read the weights makes 2.7 ms. Measured: 2.8 ms. So the starts are still more than half of the time. Piece 12 goes after them.
