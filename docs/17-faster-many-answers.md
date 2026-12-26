# Piece 17: a faster step for many answers

**Code:** `engine/many.py`, `multiply_few` in `engine/prefill.py`, `mul_mat_narrow` in `engine/kernels/prefill.cu`, `store_streams` in `engine/kernels/attention.cu`. **Run:** `python -m bench.many --shapes --parts` (needs the RTX 3060)

Not timed on the card yet.

## The problem

[Piece 10](10-many-answers.md) writes many answers to one prompt at once. One step gives every answer (a "stream") one more token. With 128 or 256 streams it beats llama.cpp's fastest setting, but **with 32 streams it reaches only 0.55 to 0.71 of llama.cpp's speed**. A step costs 10.3 ms with 32 streams and a 512-token prompt, and 14.6 ms with 128 streams: a quarter of the work takes 70% of the time.

- **32 streams pay for 128.** `mul_mat_super` was built for prompts. One block computes 128 rows x 128 tokens, so 32 streams are padded to 128, and three quarters of the result is thrown away.
- **Most of the card is idle in small matrices.** The matrix that writes back into the model's vector gives 8 blocks of that size. The card has 28 SMs, so 20 of them wait.
- **594 kernels per step, started one by one.** With 128 streams the CPU needed 4.8 of 17.5 ms just to queue them.

## What changed

**Smaller blocks for the multiply.** `mul_mat_narrow` is the same code with 32 columns per block, and 128, 64 or 32 rows:

| Rows x columns | Threads | Shared memory | Blocks that fit in one SM |
| --- | ---: | ---: | ---: |
| 128 x 128 (`mul_mat_super`) | 512 | 82,944 | 1 |
| 128 x 32 | 256 | 42,240 | 2 |
| 64 x 32 | 128 | 27,904 | 3 |
| 32 x 32 | 64 | 20,736 | 4 |

The price: four narrow blocks fetch the same weights four times where one wide block fetches them once. They run next to each other, so many of those reads should come from the L2 cache. The timing has to show how many.

**The shape is chosen by a small calculation.** The card works in rounds of 28 SMs. `Shape.cost` counts the rounds and multiplies by the work one SM does in a round, and the engine takes the shape with the lowest cost. It assumes that every shape computes equally fast per SM, which only the card can confirm. `--shapes` times all of them, and `many.shape` forces one.

**One graph per step.** As in pieces 12 and 16, all kernels of a step are recorded once, and one call starts them. The arguments of a recorded kernel can't change, so what does change sits in GPU memory in a struct called `Now`: the prompt's length, the number of tokens written so far, the seed and the temperature. The last kernels of the graph raise the count and choose the next tokens, so the CPU does nothing between steps.

**Fewer kernels.** Q, K and V are one multiply, and so are gate and up, as in piece 16. `store_streams` stores all three at once. A layer is 14 kernels instead of 21, and a step 398 instead of 594.

By that calculation the multiplies of one step have this much work left, as a share of piece 10's:

| Streams | Multiply work left |
| ---: | ---: |
| 32 | 22% |
| 128 | 55% |
| 256 | 80% |

## How the code works

- **`Step`** extends `ReadPrompt` of piece 16. It replaces two things: how to multiply, and what attention is. The rest of the layer is shared.
- **`Shape`** in `prefill.cu` is a template argument of `mul_mat`: weight strips per block, warps next to each other, and tiles per warp. The wide kernels compile from the same code as before.
- **`store_row`** stores one row of 128 numbers. `store_prompt` and `store_streams` both use it and differ in where the row goes.
- `GpuModel` lost its one-kernel-per-step methods, because nothing uses them any more.

## Commands I ran

```
$ python -m unittest tests.test_many tests.test_gpu_model tests.test_one_token tests.test_prefill tests.test_attention
OK
```

These ran on the emulator, which checks results and not speed. `test_small_blocks` checks that every shape gives the same result as `mul_mat_super` to the last bit. `test_block_shapes` runs the whole model in every shape.

I also compiled the kernels for the 3060 without a card. `mul_mat_narrow` uses 128 registers, which the table above counts on.

**Not done yet:** the 3060. These are the commands for it:

```
REAL_GPU=1 python -m unittest tests.test_many tests.test_prefill
python -m bench.many --speed --shapes --parts --blocks --model qwen3-0.6b-q4k.gguf
```
