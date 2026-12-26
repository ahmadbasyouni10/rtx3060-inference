# Piece 11: start fewer kernels per token

**Code:** `engine/one_token.py`, `mat_vec_gated`, `add_norm` and `store_one` in `engine/kernels/`, `Start` in `engine/gpu.py`. **Run:** `python -m bench.starts` (needs the RTX 3060)

Not timed on the card yet. This page says what the timings before it showed, what changed, and how to check it.

## What the timings showed

With Qwen3 0.6B from piece 9 the engine writes 215 tokens per second, so 4.7 ms per token. llama.cpp writes 398. The weights are 0.35 GB. At 314 GB/s, reading them takes 1.1 ms. Where do the other 3.6 ms go?

`bench.mat_vec` on the 3060 points at the size of each piece of work:

| Matrix | Time | Share of 314 GB/s |
| --- | --- | --- |
| 12288 x 4096 (Qwen3 8B) | 0.095 ms | 95% |
| 4096 x 4096 | 0.036 ms | 83% |
| 1024 x 3072 (Qwen3 0.6B) | 0.013 to 0.016 ms | 35 to 43% |
| 1024 x 1024 | 0.009 to 0.012 ms | 15 to 20% |

The kernel is close to the limit on large matrices and far from it on small ones. The small numbers are rough: they were taken before the benchmark warmed the card up properly (see piece 7). Still, each start has a fixed cost: the CPU prepares the arguments, the driver hands them over, and the GPU has to finish one kernel and fill up with the next. One token of the 0.6B model took 451 starts.

That makes fixed cost the main suspect, not proven yet. `bench.starts` measures it directly with a kernel that does almost nothing.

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

**Not done yet:** timing on the 3060. These are the commands for it, on this branch and on `piece-9-gguf` for the comparison:

```
python -m bench.starts
python measure.py --speed --parts --model qwen3-0.6b-q4k.gguf
```
