# Piece 15: smaller blocks for the token-writing kernel

**Code:** `WARPS` in `engine/kernels/mat_vec.cu` and `engine/mat_vec.py`, `bench/tune_mat_vec.py`. **Run:** `python -m bench.tune_mat_vec` (needs the RTX 3060)

On the 3060 this did not settle anything: the timings against piece 14 were too noisy. Piece 17 looks at the question again, matrix by matrix.

## The question

After piece 14, Qwen3 8B writes about as fast as llama.cpp. `measure.py --parts` shows how fast each multiply reads its weights inside a graph:

| Matrix | Blocks | GB/s |
| --- | --- | --- |
| Output, 151936 x 4096 | 4,748 | 336 |
| Gate and up, 2 x 12288 x 4096 | 384 | 328 |
| Down, 4096 x 12288 | 128 | 291 |
| Q, K and V, 6144 x 4096 | 192 | 284 |
| Output of attention, 4096 x 4096 | 128 | 262 |

So the memory can do at least 336 GB/s, more than the 314 I measured at the start of the project. Matrices with few blocks don't get there.

A likely reason: a block has 256 threads with 72 registers each, and the register memory of an SM has room for three of those. The 28 SMs run 84 blocks at a time. A matrix with 128 blocks needs one full round and then a second one that is half empty.

## The change

Blocks have 4 warps instead of 8, so twice as many fit and all 128 can run at once. The first run of the tuning script, with 4 warps, read 308 GB/s for `down`, 305 for Q, K and V, and 282 for the output of attention.

In the code that is one constant. The number of threads follows from it in `blocks()`.

## A mistake in my first comparison

The first version of the tuning script said that 4 warps beat 8 by 30%, and that a kernel which only reads is no faster than the real one. Both were wrong. `Gpu` remembered compiled kernels by name alone. All variants are called `mat_vec`, so every row of the table ran the first one, the version with 4 warps, just started with different numbers of threads.

What gave it away: the engine's own kernel, with 8 warps, was much faster than the same kernel in the table. Kernels are now remembered by file and name. Only the first row of that table was valid, and those are the numbers above.

## Commands I ran

```
$ python -m unittest tests.test_mat_vec tests.test_one_token tests.test_gpu_model tests.test_attention tests.test_prefill tests.test_many tests.test_gguf tests.test_four_bit
OK
```

These ran on the emulator.

## On the 3060

Chrome was using the GPU during these runs, so they are rough. Qwen3 8B, written tokens per second over three rounds: 68.0, 64.6, 65.8 with this piece and 68.9, 63.9, 68.1 with piece 14. No clear difference.

`python -m bench.tune_mat_vec`, GB/s, part of the table:

| | 4096 x 4096 | 6144 x 4096 | 12288 x 4096 | 4096 x 12288 | 151936 x 4096 |
| --- | --- | --- | --- | --- | --- |
| 4 warps | 288 | 275 | 297 | 287 | 307 |
| 8 warps | 278 | 286 | 319 | 298 | 334 |
| Only reading, 8 warps | 321 | 326 | 333 | 332 | 338 |

So my reason for 4 warps holds at most for matrices with few blocks. With many blocks, 8 warps look better. Pure reading shows that up to about 10% may be left in some of the multiplies.
