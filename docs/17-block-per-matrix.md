# Piece 17: the right block size for each matrix

**Code:** `warps` in `engine/mat_vec.py`, `engine/kernels/mat_vec.cu`, `bench/tune_mat_vec.py`. **Run:** `python -m bench.tune_mat_vec` (needs the RTX 3060)

Not timed on the card yet.

## The problem

Between pieces 14 and 16, writing with Qwen3 0.6B fell from 545 to 510 tokens per second. In between, piece 15 had changed every block from 8 warps to 4.

The number of blocks is fixed: one for every 32 rows. So the number of warps decides how much of the card is reading at the same time:

| Matrix | Blocks | With 4 warps | With 8 warps |
| --- | --- | --- | --- |
| 0.6B, output of attention and down | 32 | 128 warps read | 256 warps read |
| 8B, down | 128 | 512 | 672, then a second round with 44 blocks |
| 8B, gate and up | 384 | many rounds | many rounds |

At most 672 of these warps fit on the card. With 32 blocks, 4 warps each leave most of it empty. That fits what happened, but it is a guess until it is timed.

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

**Not done yet:** the 3060. These are the commands for it:

```
python -m bench.tune_mat_vec
python measure.py --speed --parts --model qwen3-0.6b-q4k.gguf
```
