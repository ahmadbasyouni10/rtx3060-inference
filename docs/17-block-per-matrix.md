# Piece 17: the right block size for each matrix

**Code:** `warps` in `engine/mat_vec.py`, `engine/kernels/mat_vec.cu`, `bench/tune_mat_vec.py`. **Run:** `python -m bench.tune_mat_vec` (needs the RTX 3060)

On the 3060, Qwen3 0.6B writes 516 to 541 tokens per second with this, against 475 and 496 without it in the same session. The 8B model shows no clear difference.

## The problem

Between pieces 14 and 16, writing with Qwen3 0.6B fell from 545 to 510 tokens per second. In between, piece 15 had changed every block from 8 warps to 4.

The number of blocks is fixed: one for every 32 rows. So the number of warps decides how much of the card is reading at the same time:

| Matrix | Blocks | With 4 warps | With 8 warps |
| --- | --- | --- | --- |
| 0.6B, output of attention and down | 32 | 128 warps read | 256 warps read |
| 8B, down | 128 | 512 | 672, then a second round with 44 blocks |
| 8B, gate and up | 384 | many rounds | many rounds |

At most 672 of these warps fit on the card. With 32 blocks, 4 warps each leave most of it empty. The timings below confirm it.

## The change

The kernel takes the number of warps from the block size it is started with, 4, 8 or 16, and `warps(rows, columns)` in `engine/mat_vec.py` picks one per matrix:

- **4** if a row has only 4 super-blocks of 256 weights. More warps would have nothing to do. That is most of the 0.6B model.
- **4** if there are slightly too many blocks to fit at once with 8 warps, 84 to 210. The second round would be mostly empty.
- **8** otherwise.

The loop is compiled once for each number of warps. Leaving the number open cost 5 to 15% more instructions, and moved registers to memory in the largest kernel.

## Two mistakes in how I measured

- **Small matrices came from the cache.** The tuning script and `measure.py --parts` repeated the same matrix many times. A small one stays in the 3 MB L2 cache, so it looked as if the memory delivered 565 GB/s, which it can't. Both now go through different weights, as a real model does.
- **One choice after the other.** If another program disturbs one of them, it looks slow. The choices now take turns.

`bench.tune_mat_vec` now lists every matrix of both models, and marks what the engine uses with a star.

## Commands I ran

```
$ python -m unittest tests.test_mat_vec tests.test_one_token tests.test_gpu_model tests.test_many
OK
```

These ran on the emulator. A new test runs the kernel with 4, 8 and 16 warps.

## On the 3060

**Every matrix alone.** `python -m bench.tune_mat_vec`, GB/s inside a graph, first of two runs. The second agrees within about 1%. The engine's choice is in bold, and it is the fastest one every time:

| | 4 warps | 8 warps | 16 warps |
| --- | --- | --- | --- |
| 0.6B, Q, K and V | **228** | 196 | 114 |
| 0.6B, output of attention | 128 | **158** | 119 |
| 0.6B, gate and up | **245** | 225 | |
| 0.6B, down | 139 | **161** | 150 |
| 0.6B, output | **325** | 303 | 135 |
| 8B, Q, K and V | **306** | 284 | 275 |
| 8B, output of attention | **285** | 274 | 260 |
| 8B, gate and up | 320 | **325** | |
| 8B, down | **308** | 293 | 292 |
| 8B, output | 331 | **332** | 312 |

Gate and up share a block, so 16 warps each would need 1,024 threads. The kernel doesn't have that version.

**The whole model.** `measure.py --speed` and `llama-bench` in turns, two rounds, tokens per second. Discord, Chrome and the desktop used some of the GPU in most of these runs, so they are noisy:

| | Piece 17 | Piece 16 | llama.cpp |
| --- | --- | --- | --- |
| Qwen3 0.6B, write 128 | 541, 516 | 475, 496 | 370, 375 |
| Qwen3 0.6B, read 512 | 21,227, 18,422 | 19,545, 20,993 | 16,806, 17,454 |
| Qwen3 0.6B, read 2,048 | 17,541, 16,611 | 16,706, 17,498 | 14,929, 16,381 |
| Qwen3 8B, write 128 | 66.3, 69.3 | 69.1, 69.2 | 67.4, 67.4 |
| Qwen3 8B, read 512 | 2,766, 2,549 | 2,760, 2,753 | 2,222, 2,223 |
| Qwen3 8B, read 2,048 | 2,584, 2,519 | 2,569, 2,559 | 2,147, 2,145 |

- **Reading** uses none of the code that changed here, so its differences show how large the noise is: up to 15%.
- **Writing with the 0.6B** gained about 9% on average, and both runs beat both runs of piece 16. A later run gave 537.
- **Writing with the 8B** has one slow run, 66.3, with two other programs on the card. The later run gave 69.6.

The numbers in the main readme stay those of [piece 16](16-fuller-rounds.md), which ran on a quiet card.

**Where a written token's time goes**, `--parts`, inside a graph:

| | 0.6B | 8B |
| --- | --- | --- |
| Gate and up | 0.41 ms | 6.22 ms |
| Down | 0.34 ms | 3.34 ms |
| Q, K and V | 0.32 ms | 1.69 ms |
| Output of attention | 0.23 ms | 1.23 ms |
| Output | 0.27 ms | 1.07 ms |
| Attention | 0.41 ms | 0.75 ms |
| Together | 1.98 ms | 14.32 ms |
