# Piece 5: the prompt-reading kernel

**Code:** `engine/kernels/prefill.cu`, started from `engine/prefill.py`. **Run:** `python -m bench.prefill` (needs the RTX 3060)

This is the first GPU kernel: `D = W·X`, with 4-bit weights `W` and one column of activations in `X` per prompt token.

**Result:** 1.35 ms against llama.cpp's 2.18 to 2.20 ms on the same card, about 38% less time. That is one matrix multiply (4096 x 14336 weights, 512 tokens), not a whole model. llama.cpp ran on Windows and this ran in WSL 2.

## Why start here

- **Decode** (writing) reads every weight once per token, so memory bandwidth is the limit. On a 9B model, 314 GB/s divided by 5.10 GB gives a ceiling of 62 tokens/s, and llama.cpp already reached 52 to 55.
- **Prefill** (reading) reads each weight once and uses it for 512 tokens. Arithmetic is the limit. By my estimate llama.cpp used about 28% of the card's tensor cores there, so there was room.

## Words you need

- **SM:** one of the 3060's 28 processors. Each has its own registers and about 100 KB of fast **shared memory**.
- **Warp:** 32 threads that execute the same instruction together.
- **Block:** a group of warps on one SM that can share memory and wait for each other. Here a block is 16 warps.
- **Tensor core:** the unit behind the `mma` instruction. One `mma` multiplies a 16 x 16 tile by a 16 x 8 tile, 2,048 multiply-adds.

## How the code works

1. **Round the activations** to 8 bits (`quantize_super`), because tensor cores are fastest on small integers.
2. **Split the work.** A block computes 128 rows x 128 tokens, and each warp owns 16 rows x 64 tokens.
3. **Stream the inputs.** `cp.async` copies weights and activations into shared memory in the background. There are three slots of 128 weights: one in use, two arriving. See the loop in `mul_mat`.
4. **Multiply.** `dot32` splits packed bytes into 4-bit halves and issues two `mma`.
5. **Scale.** Q4_K has one scale per 32 weights. `mul_mat_i2f` applies it in floating point, like llama.cpp. `mul_mat_super` keeps it in integers and converts to float once per 128 weights.

Weights are stored in the order in which threads read them (`to_strips` in `four_bit.py`), so no thread has to shuffle data around.

`mul_mat_super` pays with coarser rounding: one activation scale per 256 values instead of 32. To see if that hurts, I compared next-token predictions of Qwen3 0.6B with the 16-bit model. The numbers are KL divergence, where 0 means unchanged:

| | English | Code | Arabic |
| --- | ---: | ---: | ---: |
| 4-bit weights, activations not rounded | 0.153 | 0.120 | 0.511 |
| one scale per 32 | 0.154 | 0.121 | 0.511 |
| one scale per 256 | 0.152 | 0.121 | 0.520 |

The 4-bit weights cause nearly all of the change. This was one small model and at most 384 tokens per text.

## How it got faster

Total time in ms, December 2026:

| Version | `super` | `i2f` | What changed |
| --- | ---: | ---: | --- |
| llama.cpp b12973 | | 2.18 to 2.20 | |
| 1 | 2.38 | 2.69 to 2.85 | 8 warps per SM. Slower than llama.cpp |
| 2 | 1.57 to 1.59 | 2.03 to 2.05 | 16 warps. The rounding step reads memory in order: 0.80 ms down to 0.11 ms |
| 3 | same kernel | | Added a probe that switches parts off. Fetching data was the largest avoidable cost |
| 4 (this one) | 1.35 | 1.79 to 1.80 | Fetch two steps ahead, weights through shared memory, one barrier per step |

**Two guesses were wrong.** I expected instruction count to be the limit in version 1, and it was not: a single block took as long as 28 together, so blocks were waiting inside themselves. I also expected version 4 to gain from running blocks that share weights side by side. That gave only 1 to 4%.

**What is left:** the kernel reaches about 40% of the tensor cores' measured speed. Also, 128 blocks on 28 SMs need 5 rounds, and the last round has only 16 blocks.

## Commands I ran

On the 3060, with the benchmark this piece's `bench/` folder comes from:

```
$ python bench.py
  kernel   total ms   multiply ms   G mul-add/s   of tensor peak   error
  i2f         1.791         1.683         16784              30%   2.8e-05
  super       1.346         1.243         22340              40%   4.8e-05
```

A second run gave 1.799 and 1.352 ms. llama.cpp was timed before and after with `bench/llamacpp.ps1`, which calls the engine inside LM Studio: 2.195 and 2.184 ms.

Without a GPU:

```
$ python -m unittest tests.test_prefill
Ran 3 tests in 2.622s
OK
```

`tests/emulator` runs the real kernel source on the CPU, emulating every thread, and compares with numpy. Background copies land as late as the rules allow, so reading too early fails the test. `REAL_GPU=1 python -m unittest tests.test_prefill` runs the same tests on the card.
